"""A compaction source over mv2's normalized transcript, for any harness whose adapter reads its sessions in
normalized form and runs a normalized turn once (plugin API 1.27).

A harness's own module is then a descriptor: it names the harness, its builder defaults and checks, and whether the
harness is on only where its settings turn it on (OPT_IN), and subclasses NormalizedCompaction. Everything about
reading, building and rendering is here, the same for every such harness.

Claude keeps its own source (sources/claude) for now: its hook compacts in the middle of a turn, where a normalized
read with no explicit end is refused, and its native path carries fixes checked live. Tests hold the two readings of
a Claude conversation to the same turns and leaves, so moving Claude over later is one registration.

How the normalized entries become GOAT's turns (read_turns):
- A turn's prompt is its opening input, whatever started it (a prompt, a message from another agent, a task's
  notice, a scheduled firing), with every prompt answered together with it (joined prompts), each part verbatim.
- Input that arrives later in the turn (a steer, a queued follow-up after a reply, a notice) is a `user_text` leaf,
  so a message nothing has answered yet stays whole at the end of the newest turn (schedule.unanswered).
- The agent's text is an `asst_text` leaf; a tool call and its result (by call ID) are one `tool_exchange` leaf, so
  a merge never separates them; a call with no result is a `tool_use` leaf and a result with no call a `tool_result`.
- A command turn is kept when its output reached the model (`/multiverse inbox`), else dropped as display-only.
- Thinking is left out (its tokens count as `omitted`), and so are set-up (session context), harness notes, entries
  a rewind left, and every compaction with the entries it kept: GOAT always builds from the original entries still
  on the history, never from an earlier compaction's copies, its own or the harness's.

Leaves are keyed by the entries' refs and turns by their IDs, which mv2 keeps stable across reads.
"""
from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
import threading
import time

from multiverse.plugins import api

from ...engine.model import Leaf, Node, Turn, estimate_tokens
from ...engine.pipeline import CompactionError
from ...engine.store import Store
from ..claude import merge as merging

BUSY_SECONDS = 60.0  # how long a patient read waits out a transcript mv2 refuses for a moment
PAGE = 50            # turns a page asks for
READS = 3            # times a read starts again when the conversation changed under it

# The turns' opening input: what can start a turn, and what arrives in a running one.
INPUT = ('prompt', 'agent_message', 'task_notice', 'scheduled_prompt')
# Never conversation for compaction: see the module's docstring.
SKIPPED = ('thinking', 'session_context', 'harness_note', 'compaction')

BUILDER_DEFAULTS: dict = {}  # a harness's descriptor names its own
OPT_IN = True                # a harness added this way is on only where its settings turn it on


class NormalizedError(CompactionError, ValueError):
    """The conversation can't be read or installed as it is; the compaction fails with this reason."""


def check_builder(builder, harness=None, notes=None):
    """Raise ValueError naming the field when `builder` can't build trees: a model is needed, and the harness must
    run it."""
    if not isinstance(builder.model, str) or not builder.model.strip():
        raise ValueError('model: choose the model that builds trees for this harness')
    if harness is not None:
        try:
            found = harness.check(builder.model)
        except (api.AccessDenied, api.ModelsUnavailable):
            return  # can't be told now: the run judges it
        if not found.ok:
            raise ValueError(f'model: {getattr(found, "reason", None) or "this harness does not run " + builder.model}')


# Reading ---------------------------------------------------------------------------------------------------------

def _texts(parts) -> str:
    return '\n\n'.join(part.text for part in parts or () if getattr(part, 'kind', None) == 'text' and part.text)


def _images(parts) -> int:
    return sum(1 for part in parts or () if getattr(part, 'kind', None) == 'image')


def _ref(entry) -> str:
    """The entry's stable ID for a leaf: its ref, with the part when one stored row gave several entries."""
    ref = entry.ref or entry.cursor or ''
    return ref if entry.part_index is None else f'{ref}#{entry.part_index}'


def _input_text(entry) -> tuple[str, int]:
    """An input entry's text as the model saw it, and its images."""
    body = entry.body
    kind = entry.kind
    if kind == 'prompt':
        return _texts(body.parts), _images(body.parts)
    if kind == 'scheduled_prompt':
        return body.prompt or '', 0
    if kind == 'user_shell':
        output = '\n'.join(text for text in (body.output, body.stderr) if text)
        return f'!{body.command}' + (f'\n\n{output}' if output else ''), 0
    if kind == 'user_command':
        named = f'/{body.name}' + (f' {body.args}' if body.args else '')
        return named + (f'\n\n{body.output}' if body.output else ''), 0
    content = getattr(body, 'content', ()) or ()
    text = _texts(content) or getattr(body, 'summary', None) or ''
    return text, _images(content)


def _arguments(call) -> dict:
    data = api.normalized.entry_to_data(call)['body']
    return data.get('arguments') or {}


def _leaf(kind, entries, content, text) -> Leaf:
    preview = ' '.join(text.split())[:200]
    return Leaf(kind, tuple(_ref(entry) for entry in entries), estimate_tokens(text), preview,
                {**content, 'entries': list(entries)})


# How a tool's result says it failed: tools say it by `outcome` (a shell by `state`), in their own words.
FAILED = frozenset({'error', 'failed', 'http_error', 'killed', 'timed_out'})


def _failed(result) -> bool:
    detail = result.body.detail
    return (result.body.interruption is not None or getattr(detail, 'outcome', None) in FAILED
            or getattr(detail, 'state', None) in FAILED)


def _exchange(call, result) -> Leaf:
    arguments = _arguments(call)
    result_text = _texts(result.body.content)
    error = _failed(result)
    content = {'tool_use_id': call.body.call_id, 'name': call.body.tool, 'input': arguments,
               'result_text': result_text, 'is_error': bool(error)}
    return _leaf('tool_exchange', (call, result), content, f'{call.body.tool} {arguments} {result_text}')


def read_turn(turn, dropped_commands=('compact',)) -> Turn | None:
    """One normalized turn as GOAT's Turn, or None for one with nothing of the conversation (the set-up before the
    first prompt). A command turn is kept only when its output reached the model, and never when it is one of
    `dropped_commands` (the harness's own compaction command leaves nothing to keep)."""
    entries = [entry for entry in turn.entries if not entry.abandoned]
    if turn.kind == 'command':
        command = next((entry for entry in entries if entry.kind == 'user_command'), None)
        if command is None:
            return None
        named = f'/{command.body.name}' + (f' {command.body.args}' if command.body.args else '')
        prompt = _leaf('prompt', (command,), {'text': named, 'parts': [{'text': named, 'images': 0}]}, named)
        if not command.body.model_saw or command.body.name in dropped_commands:
            return Turn(turn.id or command.ref, prompt, [], dropped=f'the display-only command {named}')
        leaves = []
        if command.body.output:  # what the model read, summarized like any other input (a leaf of its own)
            output = Leaf('user_text', (f'{_ref(command)}#output',), estimate_tokens(command.body.output),
                          ' '.join(command.body.output.split())[:200], {'text': command.body.output, 'entries': []})
            leaves.append(output)
        return Turn(turn.id or command.ref, prompt, leaves)
    opening, leaves, omitted, calls = [], [], 0, {}
    for entry in entries:
        kind = entry.kind
        if kind == 'thinking':
            omitted += estimate_tokens(entry.body.text or '')
            continue
        if kind in SKIPPED:
            continue
        if kind in INPUT and not leaves:  # the opening input, and every prompt answered together with it
            opening.append(entry)
        elif kind in (*INPUT, 'user_shell', 'user_command'):
            if kind == 'user_command' and not entry.body.model_saw:
                continue
            text, images = _input_text(entry)
            leaves.append(_leaf('user_text', (entry,), {'text': text, 'images': images}, text))
        elif kind == 'text':
            text = _texts(entry.body.parts)
            if text.strip():
                leaves.append(_leaf('asst_text', (entry,), {'text': text}, text))
        elif kind == 'tool_call':
            arguments = _arguments(entry)
            calls[entry.body.call_id] = len(leaves)
            leaves.append(_leaf('tool_use', (entry,), {'tool_use_id': entry.body.call_id, 'name': entry.body.tool,
                                                      'input': arguments}, f'{entry.body.tool} {arguments}'))
        elif kind == 'tool_result':
            at = calls.pop(entry.body.call_id, None)
            if at is not None:  # one leaf for the pair, where the call stands
                leaves[at] = _exchange(leaves[at].content['entries'][0], entry)
            else:
                text = _texts(entry.body.content)
                leaves.append(_leaf('tool_result', (entry,), {'tool_use_id': entry.body.call_id, 'text': text,
                                                             'is_error': _failed(entry)}, text))
    if not opening and not leaves:
        return None
    prompt = None
    if opening:
        parts = [dict(zip(('text', 'images'), _input_text(entry))) for entry in opening]
        text = '\n\n'.join(part['text'] for part in parts if part['text'])
        # Leaf.images is the image part of its tokens; no image is installed here, so a count is only noted (parts).
        prompt = _leaf('prompt', opening, {'text': text, 'parts': parts}, text)
    return Turn(turn.id or (opening or [entries[0]])[0].ref or 'preamble', prompt, leaves, omitted=omitted)


def read_turns(normalized_turns, dropped_commands=('compact',)) -> list[Turn]:
    """The normalized turns as GOAT's turns, oldest first."""
    return [found for found in (read_turn(turn, dropped_commands) for turn in normalized_turns) if found is not None]


# The source ------------------------------------------------------------------------------------------------------

class NormalizedCompaction:
    """CompactionSource over the agent's normalized transcript; a harness's descriptor subclasses it."""
    harness = ''
    keeps_images = False  # images are noted, not installed, until a harness's install is checked with them
    builder_defaults: dict = BUILDER_DEFAULTS
    dropped_commands = ('compact',)  # the harness's commands whose turns are never conversation

    def __init__(self, harness, session, agent=None, tip=None, generation=None):
        """`harness` is the agent's api.HarnessInfo, `session` its api.SessionInfo, `agent` its api.Agent (what
        reads its transcript). `tip` and `generation`, from a compaction request, pin the reads to the conversation
        it was asked for."""
        self.harness_info, self.session, self.agent = harness, session, agent
        self.store = Store(Path(session.directory))
        self.tip, self.generation = tip, generation
        self.deadline = None  # a time.monotonic() no run may outlive (a history request's), or None
        self.ends: dict[str, str | None] = {}  # turn ID: how it ended (None while it runs)
        self._runs: set[threading.Event] = set()
        self._lock = threading.Lock()
        self._cancelled = False
        self._stop = threading.Event()

    # Runs ------------------------------------------------------------------

    def _harness(self):
        return self.agent.universe.harness(self.session.harness) if self.agent is not None else None

    def check_builder(self, builder):
        type(self)._check(builder, self._harness())

    _check = staticmethod(check_builder)

    def fallback_problem(self, builder):
        return None

    def run_effort(self, model, effort):
        return effort  # the run judges a model that takes none, and says so

    def run_once(self, messages, **request):
        if self.deadline is not None:  # no run starts after the deadline, and none outlives it
            left = self.deadline - time.monotonic()
            if left <= 0:
                raise api.RunError("the request's deadline has passed", kind='cancelled')
            request['timeout'] = min(request.get('timeout') or left, left)
        harness = self._harness()
        if harness is None:
            raise api.RunError('This agent has no harness to run', kind='unavailable')
        event = threading.Event()
        with self._lock:
            if self._cancelled:
                raise api.RunError('cancelled', kind='cancelled')
            self._runs.add(event)
        try:
            return harness.run_once(messages, agent=self.agent, cancel=event, **request)
        finally:
            with self._lock:
                self._runs.discard(event)

    def cancel(self):
        self._stop.set()
        with self._lock:
            self._cancelled = True
            for event in self._runs:
                event.set()

    # Protocol ----------------------------------------------------------------

    def unavailable(self):
        return None

    def session_id(self):
        return self.session.native_id

    def _page(self, patient, **where):
        deadline = time.monotonic() + (BUSY_SECONDS if patient else 0)
        while True:
            try:
                return self.agent.normalized_transcript(limit=PAGE, include_media=False, **where)
            except api.TranscriptUnavailable as error:
                if getattr(error, 'in_turn', False):  # mv2 asks not to poll a turn: read again once it has ended
                    raise NormalizedError(f'the {self.harness} agent is in a turn; compact once it has ended') from None
                if patient and getattr(error, 'retry', False) and time.monotonic() < deadline:
                    if self._stop.wait(1.0):
                        raise NormalizedError('the read was cancelled') from None
                    continue
                raise NormalizedError(f"the {self.harness} transcript can't be read: {error}") from None

    def _gap(self, page):
        if page.transcript.gap:
            raise NormalizedError(f'the {self.harness} transcript has a gap ({page.transcript.gap}), so compacting it '
                                  'would drop part of the conversation')

    def _read(self, patient):
        """Every normalized turn, oldest first, at one tip and generation; a gap on any page fails the read."""
        for _ in range(READS):
            try:
                page = self._page(patient, tip=self.tip, generation=self.generation)
                self._gap(page)
                tip = self.tip or page.transcript.tip
                generation = self.generation or page.generation
                found = list(page.turns)
                while not page.at_end:
                    page = self._page(patient, after=page.next, tip=tip, generation=generation)
                    self._gap(page)
                    found += page.turns
            except api.TranscriptChanged:
                continue  # the conversation moved while it was read: read it again from the start
            return found
        raise NormalizedError(f'the {self.harness} transcript kept changing while it was read')

    def turns(self, live=None, patient=True):
        normalized = self._read(patient)
        read = read_turns(normalized, self.dropped_commands)
        seen, twice = set(), set()
        for turn in read:
            (twice if turn.id in seen else seen).add(turn.id)
        if twice:  # turns are keyed by ID: a second would overwrite the first, and part of the conversation vanish
            raise NormalizedError(f'the {self.harness} transcript names turn {sorted(twice)[0]} twice, so it '
                                  "can't be compacted without losing part of it")
        self.ends = {turn.id: turn.end_state for turn in normalized if turn.id}
        return read

    def verify(self, offered):
        """Nothing to check here: mv2 checks a replacement covers the conversation up to the request's tip."""

    def completed(self, turns, marker):
        return [turn for turn in turns if self.ends.get(turn.id) is not None]

    def ended(self, turns, marker):
        return self.completed(turns, marker)

    def storing(self, turns, marker):
        return False  # a normalized turn has ended only once mv2 holds all of it

    # Building ----------------------------------------------------------------

    def _as_turn(self, turn):
        """The turn's own entries as one normalized turn, for the first merge step: every leaf verbatim, no
        thinking (it is no part of compaction)."""
        entries = [entry for leaf in ([turn.prompt] if turn.prompt else []) + turn.leaves
                   for entry in leaf.content.get('entries', ())]
        entries = [replace(entry, in_context=True, cursor=None) for entry in entries]
        return api.normalized.Turn(id=turn.id, entries=tuple(entries))

    def merge(self, turn, frontier, builder):
        first = len(frontier) == len(turn.leaves) and all(isinstance(entry, Leaf) for entry in frontier)
        messages = ([self._as_turn(turn), *merging.BRIDGE] if first
                    else merging.from_frontier(turn, frontier, {}, images=False))
        instruction = merging.INSTRUCTION.format(n_entries=len(frontier),
                                                 frontier_index=merging.frontier_index(frontier))
        return merging.parse(merging._run(self, messages, instruction, merging.SYSTEM_PROMPT, builder, 'merge'))

    def summarize(self, parts, instruction, system, builder):
        return merging.summarize(self, parts, instruction, system, builder)

    # Installing --------------------------------------------------------------

    def render(self, turns, frontiers, offered, images, summaries=()):
        return render(turns, frontiers, summaries)


# Rendering -------------------------------------------------------------------------------------------------------

def _note(count: int) -> str:
    return f'_[{count} image(s) omitted to fit compaction budget]_'


def _plain(value) -> bool:
    """Whether `value` is public content only: no opaque payload, file, image, audio, resource or nested tool entry,
    which a replacement can't carry (mv2 refuses them)."""
    N = api.normalized
    if isinstance(value, (N.OpaquePayload, N.ImagePart, N.FilePart, N.AudioPart, N.ResourcePart, N.ResourceLinkPart,
                          N.ToolCall, N.ToolResult)):
        return False
    if is_dataclass(value):
        return all(_plain(getattr(value, item.name)) for item in fields(value))
    if isinstance(value, (tuple, list)):
        return all(map(_plain, value))
    if isinstance(value, Mapping):
        return all(map(_plain, value.values()))
    return True


# Actions run inside a script whose record a kept copy leaves out: a comparison of the model's requests showed each
# puts nothing into its input beyond the script's own output. Any other kind inside a script keeps it refused.
SHOWN_IN_OUTPUT = frozenset({'shell'})


def _without_actions(detail):
    """A completed script's detail without the record of what ran inside it, where every action is a shell command
    that ran to its end (answered by its own result, not interrupted, not left running in the background) and
    carries nothing a replacement can't: the script's output already shows it. Else the detail as it is, which the
    ban on nested tools refuses."""
    N = api.normalized
    if not (isinstance(detail, N.RunScriptDetail) and detail.outcome == 'completed' and detail.actions):
        return detail
    for action in detail.actions:
        call, result = action.call, action.result
        if call.tool not in SHOWN_IN_OUTPUT or call.unanswered or result is None or result.interruption is not None:
            return detail
        if not call.call_id or result.call_id != call.call_id:
            return detail
        finished = isinstance(result.detail, N.ShellDetail) and result.detail.state == 'completed'
        if not finished or result.detail.task_id or not _plain((call.arguments, result.detail, result.content)):
            return detail
    return replace(detail, actions=())


def _clean_exchange(call, result, turn_id):
    """A kept tool exchange as a replacement carries it: the public call and result only (no native payload), a
    result's images noted in its text, a completed script without the record of shell commands run inside it (the
    model saw only the script and its output); anything else it can't carry fails the compaction, naming the call."""
    N = api.normalized
    images = sum(1 for part in result.body.content if getattr(part, 'kind', None) == 'image')
    content = tuple(part for part in result.body.content if getattr(part, 'kind', None) != 'image')
    if images:
        content += (N.TextPart(text=_note(images)),)
    used = replace(call.body, native=None)
    answered = replace(result.body, native=None, content=content)
    if result.body.interruption is None:
        answered = replace(answered, detail=_without_actions(answered.detail))
    if result.body.interruption is not None or not _plain(used.arguments) or not _plain((answered.detail, content)):
        raise NormalizedError(f'turn {turn_id} keeps the tool call {call.body.call_id}, whose '
                              + ('interrupted result' if result.body.interruption is not None else 'content')
                              + " a replacement can't carry; compact again once it is summarized")
    return used, answered


def render(turns, frontiers, summaries=()) -> dict:
    """The compacted conversation as normalized entries, each with a local ID of its own (`goat-N`) and the refs
    it stands for: {'entries' (their plain data), 'sources', 'count', 'built', 'dropped', 'messages': []}.

    Only public content goes back, as mv2's replacement takes it: every prompt and input is a plain user prompt of
    its text (no source or other provenance; images are noted), the agent's text and summaries are its plain text,
    and a kept tool exchange is its call and result without native payloads. Summaries come first, then each kept
    turn: its prompt, then its frontier in order. A tool call goes back only with its result: a call left with none
    (a turn stopped mid-call), a result whose call is gone, or an exchange a replacement can't carry (an interrupted
    result, opaque or file content) fails the compaction saying so rather than invent or drop anything."""
    N = api.normalized
    built, sources, counts = [], [], {'dropped': 0}

    def add(body, role, stands_for=()):
        built.append(N.Entry(body=body, role=role, ref=f'goat-{len(built) + 1}'))
        sources.append({'stands_for': list(stands_for)})

    def prompt(text, images=0, stands_for=()):
        if images:
            text = f'{text}\n\n{_note(images)}' if text else _note(images)
        if text.strip():
            add(N.Prompt(parts=(N.TextPart(text=text),)), 'user', stands_for)
        else:
            counts['dropped'] += 1

    for text in summaries:
        prompt(text)
    for turn in turns:
        if turn.prompt is not None:
            parts = turn.prompt.content.get('parts') or [{}]
            for entry, part in zip(turn.prompt.content.get('entries', ()), parts):
                text, count = part.get('text') or '', part.get('images', 0)
                prompt(text if text.strip() or count else '_(no user prompt for this turn)_', count, (_ref(entry),))
        for item in frontiers[turn.id]:
            if isinstance(item, Node):
                add(N.Text(parts=(N.TextPart(text=item.summary.strip()),)), 'assistant',
                    [ref for leaf in _under(item) for ref in leaf.refs])
            elif item.kind in ('tool_use', 'tool_result'):
                what = 'a tool call with no result' if item.kind == 'tool_use' else 'a tool result whose call is gone'
                raise NormalizedError(f'turn {turn.id} keeps {what} ({item.content.get("tool_use_id")}), which '
                                      'cannot be installed; compact again once the turn has ended')
            elif item.kind == 'tool_exchange':
                call, result = item.content['entries']
                used, answered = _clean_exchange(call, result, turn.id)
                add(used, 'assistant', (_ref(call),))
                add(answered, 'harness', (_ref(result),))
            elif item.kind == 'asst_text':
                add(N.Text(parts=(N.TextPart(text=item.content['text']),)), 'assistant', item.refs)
            elif item.kind == 'user_text':
                prompt(item.content.get('text', ''), item.content.get('images', 0), item.refs)
            else:
                counts['dropped'] += 1
    data = [N.entry_to_data(entry) for entry in built]
    return {'entries': data, 'sources': sources, 'count': len(built), 'built': len(built), 'messages': [], **counts}


def _under(node):
    for child in node.children:
        if isinstance(child, Node):
            yield from _under(child)
        else:
            yield child
