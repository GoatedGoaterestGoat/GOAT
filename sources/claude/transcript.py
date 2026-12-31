"""A Claude Code session transcript as turns of leaves, before any compaction.

Ported from Multiverse v1's parser (multiverse-plugin/vendor/compaction/parser.py)
as v1's compaction_forest() uses it: one leaf per row (`asst_text`, `tool_use`,
`tool_result`, `user_text`) and v1's token counts (about four characters a
token, images by their pixel size). Then v1's preprocessing with
`auto_merge_tool_pairs` on: each tool call and its result become one
`tool_exchange` leaf at the call's place, so no merge can separate them. Changes
for mv2:

- Thinking is no part of compaction: no leaf, never shown to the merge model,
  never delivered (a built message cannot hold a signed block, and Opus 5.5
  drops thinking whose preceding conversation changed). Its estimated size is
  kept as the turn's `omitted` tokens, for the size before compaction.

- mv2 reads the transcript (plugin API 1.14, transcripts.read): its history
  read gives the rows from the live tip back across every compaction, each
  with its label (prompt, response, tool_result, command, compaction, ...).
  Rows labelled compaction (Claude's summary, rows an install wrote, the
  boundary itself) are left out, except Claude's summary when the history
  starts there because what came before was never stored (RowPage.summary):
  it is then a turn of its own, the only record of what came before.
- Turns are mv2's: each row of a history read names its turn (Row.turn). A
  prompt or command row starts one, a command takes its output, and every
  other row joins the running prompt turn, or the preamble before the first.
- Display-only command turns are marked `dropped`, so compaction leaves them
  out wherever it looks, and their caveat rows are no part of the turn they join. `/compact` and a
  few more display commands join v1's `/context`, `/model` and `/effort`, and
  the plain "/compact" prompt row Claude 2.1 also stores is recognized.
- The mod's `/multiverse inbox` and `/multiverse send` runs are conversation
  (the inbox they read, the messages they sent): each is a turn of its own,
  its command row the prompt and its recorded output the leaf.
  `/multiverse list` and `/multiverse <name>` only display the catalog or
  confirm a prompt they submit, which is a turn of its own anyway: where
  Claude stores the arguments, they are left out like the other display-only
  commands. Claude Code 2.1.332 stores every run as a bare `/multiverse`,
  without its arguments, so a bare run is kept whenever its output reached the
  model, whatever it ran: it may be the inbox read.
- A response with several thinking blocks shares its thinking estimate among
  them by signature length; v1 charged each block the whole estimate.
- v1 folded Multiverse v1's inter-agent messages into prompts; mv2 delivers
  messages as prompts or queued commands, which are read as they are.
"""
import json
import re

from ...engine.model import Leaf, Turn, estimate_tokens
from . import images as image_tokens

# Rows that carry no conversation content.
SKIP_TYPES = frozenset({'custom-title', 'agent-name', 'permission-mode', 'file-history-snapshot', 'attachment',
                        'last-prompt', 'queue-operation', 'system', 'summary', 'mode', 'cost-state', 'atis-latch'})
# Command turns that only display something: they are dropped from compaction.
SKIP_COMMANDS = frozenset({'/context', '/model', '/effort', '/compact', '/cost', '/usage', '/status', '/statusline'})
COMMAND_NAME = re.compile(r'<command-name>(/[\w:-]+)</command-name>')
COMMAND_ARGS = re.compile(r'<command-args>(.*?)</command-args>', re.DOTALL)
COMMAND_OUTPUT = '<local-command-stdout>'
# The meta row Claude stores with a command it ran locally: never conversation.
CAVEAT = '<local-command-caveat>'
# Commands whose runs are conversation, by subcommand: what /multiverse read from
# the inbox and the messages it sent. Its other forms only display something.
CONVERSATION = {'/multiverse': frozenset({'inbox', 'send'})}
# Claude also stores the command as typed, a prompt of its own: "/compact" or "/compact keep the plan".
TYPED_COMMAND = re.compile(r'\s*(/[\w:-]+)(?:\s|$)')
# Tools whose results Claude itself may evict under pressure: an unpaired result
# of one does not earn a turn a bigger share of the budget (v1's allocation weight).
EVICTABLE = frozenset({'Read', 'Bash', 'Grep', 'Glob', 'WebSearch', 'WebFetch', 'Edit', 'Write', 'MultiEdit',
                       'NotebookEdit', 'BashOutput'})


def is_boundary(row: dict) -> bool:
    return row.get('type') == 'system' and row.get('subtype') == 'compact_boundary'



def _response(row) -> str | None:
    message = row.get('message')
    return message.get('id') if row.get('type') == 'assistant' and isinstance(message, dict) else None


def _blocks(row) -> list[dict]:
    content = (row.get('message') or {}).get('content')
    return [block for block in content if isinstance(block, dict)] if isinstance(content, list) else []


def _text_blob(row) -> str:
    parts = []
    message = row.get('message')
    for value in (row.get('content'), message.get('content') if isinstance(message, dict) else None):
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, list):
            parts.extend(block.get('text', '') or '' for block in value if isinstance(block, dict) and block.get('type') == 'text')
    return '\n'.join(parts)


def _invocation(text: str) -> tuple[str, str] | None:
    """The command a row records and its arguments: from its command-name tag, or as typed."""
    named = COMMAND_NAME.search(text)
    if named:
        found = COMMAND_ARGS.search(text)
        return named.group(1), found.group(1).strip() if found else ''
    typed = TYPED_COMMAND.match(text)
    return (typed.group(1), text[typed.end():].strip()) if typed else None


def conversation_command(name: str, args: str) -> bool:
    """Whether a command's run is conversation: /multiverse inbox and /multiverse send."""
    words = args.split()
    return bool(words) and words[0] in CONVERSATION.get(name, ())


def display_only(name: str, args: str) -> bool:
    return name in SKIP_COMMANDS or (name in CONVERSATION and not conversation_command(name, args))


def _command(row) -> str | None:
    """The display-only command a user row records, if any."""
    text = _text_blob(row)
    found = _invocation(text) if text else None
    if found is None or not display_only(*found):
        return None
    return found[0] if found[0] in SKIP_COMMANDS else ' '.join(part for part in found if part)


def _command_leaf(row, text: str) -> Leaf:
    return Leaf('user_text', (row['uuid'],), estimate_tokens(text), _preview(text, 'user'), {'text': text})


def _preview(text: str, kind: str, limit: int = 120) -> str:
    if not text:
        return f'<empty {kind}>'
    flat = ' '.join(text.split())
    return flat if len(flat) <= limit else flat[:limit - 3] + '...'


def _short_args(value, limit=80) -> str:
    if isinstance(value, dict):
        for key in ('command', 'file_path', 'path', 'url', 'query', 'pattern'):
            if isinstance(value.get(key), str):
                text = value[key]
                return text if len(text) <= limit else text[:limit - 3] + '...'
        text = json.dumps(value)
    else:
        text = str(value)
    return text if len(text) <= limit else text[:limit - 3] + '...'


def _attachment_leaf(row) -> Leaf | None:
    """A prompt the person queued mid-turn is real context; every other attachment is not."""
    attachment = row.get('attachment')
    if not isinstance(attachment, dict) or attachment.get('type') != 'queued_command':
        return None
    prompt = attachment.get('prompt')
    if isinstance(prompt, list):
        prompt = '\n'.join(block.get('text', '') for block in prompt if isinstance(block, dict) and block.get('type') == 'text')
    if not isinstance(prompt, str) or not prompt:
        return None
    return Leaf('user_text', (row['uuid'],), estimate_tokens(prompt), _preview(prompt, 'user'), {'text': prompt})


def _images(blocks) -> list[dict]:
    return [block for block in blocks if isinstance(block, dict) and block.get('type') == 'image']


def classify(row) -> Leaf | None:
    """One transcript row as a leaf, or None for rows without conversation content.

    Claude stores each content block of a response as its own row.
    """
    kind = row.get('type')
    if kind == 'attachment':
        return _attachment_leaf(row)
    if kind in SKIP_TYPES or kind is None:
        return None
    message = row.get('message')
    if not isinstance(message, dict):
        return None
    content, uuid = message.get('content'), row['uuid']
    if kind == 'user' and isinstance(content, str):
        return Leaf('user_text', (uuid,), estimate_tokens(content), _preview(content, 'user'), {'text': content})
    if kind == 'user' and isinstance(content, list):
        top = _images(content)
        pictures = sum(image_tokens.tokens(block) for block in top)
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get('type') == 'tool_result':
                result = block.get('content')
                inner = []
                if isinstance(result, list):
                    text = '\n'.join(part.get('text', '') for part in result if isinstance(part, dict) and part.get('type') == 'text')
                    inner = _images(result)
                else:
                    text = '' if result is None else str(result)
                both = pictures + sum(image_tokens.tokens(part) for part in inner)
                return Leaf('tool_result', (uuid,), estimate_tokens(text) + both, _preview(text, 'tool_result'),
                            {'tool_use_id': block.get('tool_use_id'), 'text': text, 'is_error': bool(block.get('is_error'))},
                            images=both)
            if block.get('type') == 'text':
                text = block.get('text', '') or ''
                return Leaf('user_text', (uuid,), estimate_tokens(text) + pictures, _preview(text, 'user'),
                            {'text': text, 'images': len(top)}, images=pictures)
        if top:
            return Leaf('user_text', (uuid,), pictures, f'<{len(top)} image(s)>', {'text': '', 'images': len(top)},
                        images=pictures)
        return None
    if kind == 'assistant' and isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get('type') == 'text':
                text = block.get('text', '') or ''
                return Leaf('asst_text', (uuid,), estimate_tokens(text), _preview(text, 'asst'), {'text': text})
            if block.get('type') == 'tool_use':
                name, arguments = block.get('name', '?'), block.get('input', {})
                rendered = f'{name}({_short_args(arguments)})'
                return Leaf('tool_use', (uuid,), estimate_tokens(rendered) + estimate_tokens(json.dumps(arguments)),
                            rendered, {'tool_use_id': block.get('id'), 'name': name, 'input': arguments})
    return None


def _visible_tokens(message) -> int:
    total = 0
    for block in message.get('content') or []:
        if not isinstance(block, dict):
            continue
        if block.get('type') == 'text':
            total += estimate_tokens(block.get('text', '') or '')
        elif block.get('type') == 'tool_use':
            total += estimate_tokens(block.get('name', '') + json.dumps(block.get('input', {})))
    return total


def thinking_estimates(rows) -> dict[str, int]:
    """Estimated tokens of each thinking row: its response's output tokens less the visible text.

    The estimate is per response; a response with several thinking blocks shares
    it among them by signature length (equally when no signature tells). A
    block whose text is stored never counts less than that text.
    """
    output, visible, blocks = {}, {}, {}
    for row in rows:
        message = row.get('message') if row.get('type') == 'assistant' else None
        if not isinstance(message, dict) or not message.get('id'):
            continue
        response = message['id']
        usage = message.get('usage')
        if isinstance(usage, dict) and isinstance(usage.get('output_tokens'), int) and usage['output_tokens'] > 0:
            output[response] = max(output.get(response, 0), usage['output_tokens'])
        visible[response] = visible.get(response, 0) + _visible_tokens(message)
        for block in message.get('content') or []:
            if isinstance(block, dict) and block.get('type') in ('thinking', 'redacted_thinking'):
                weight = len(block.get('signature') or block.get('data') or '') or 1
                blocks.setdefault(response, []).append((row['uuid'], weight, estimate_tokens(block.get('thinking') or '')))
    estimates = {}
    for response, entries in blocks.items():
        total = max(0, output.get(response, 0) - visible.get(response, 0))
        weights = sum(weight for _, weight, _ in entries)
        for uuid, weight, shown in entries:
            estimates[uuid] = max(shown, total * weight // weights)
    return estimates


def _summarize_result(text: str, is_error: bool, limit: int = 50) -> str:
    """v1's one-line outcome of a tool result, for a tool exchange's preview."""
    if not text:
        return '<empty result>'
    flat = text.strip()
    if is_error:
        first = flat.splitlines()[0] if flat else ''
        return 'error: ' + (first if len(first) <= limit else first[:limit - 3] + '...')
    lines = flat.count('\n') + 1
    if lines == 1:
        return flat if len(flat) <= limit else flat[:limit - 3] + '...'
    return f'ok ({lines} lines, {estimate_tokens(flat)} tok)'


def pair_tools(leaves: list[Leaf]) -> list[Leaf]:
    """v1's auto_merge_tool_pairs: each call and its result as one `tool_exchange` leaf at the call's place."""
    results = {leaf.content.get('tool_use_id'): leaf for leaf in leaves
               if leaf.kind == 'tool_result' and leaf.content.get('tool_use_id')}
    used, paired = set(), []
    for leaf in leaves:
        result = results.get(leaf.content.get('tool_use_id')) if leaf.kind == 'tool_use' else None
        if result is not None:
            used.add(id(result))
            name, arguments = leaf.content.get('name', '?'), leaf.content.get('input', {})
            text, error = result.content.get('text', '') or '', bool(result.content.get('is_error'))
            preview = f'{name}({_short_args(arguments, 60)}) -> {_summarize_result(text, error)}'
            paired.append(Leaf('tool_exchange', (*leaf.refs, *result.refs), leaf.tokens + result.tokens,
                               preview if len(preview) <= 120 else preview[:117] + '...',
                               {'tool_use_id': leaf.content.get('tool_use_id'), 'name': name, 'input': arguments,
                                'result_text': text, 'is_error': error},
                               images=leaf.images + result.images))
        elif not (leaf.kind == 'tool_result' and id(leaf) in used):
            paired.append(leaf)
    return paired


def discount_evictable(leaves: list[Leaf]) -> None:
    """v1's allocation weight: an unpaired result of an evictable tool counts for nothing."""
    names = {leaf.content.get('tool_use_id'): leaf.content.get('name') for leaf in leaves
             if leaf.kind in ('tool_use', 'tool_exchange')}
    for leaf in leaves:
        if leaf.kind == 'tool_result' and names.get(leaf.content.get('tool_use_id')) in EVICTABLE:
            leaf.weight = 0


def groups(rows, kinds) -> list[tuple[str, str, list]]:
    """mv2's turns over a history read (api.Row, in history order) as (id, kind, rows), in the order each starts:
    each row names its turn (Row.turn, API 1.14). Turns interleave (a row after a mid-turn command goes back to the
    prompt turn), so rows are gathered by that name, never sliced. `kinds` is each turn's kind from mv2's turn
    list; a turn newer than that list (stored between the two reads) takes the label of its first row."""
    result, by_id = [], {}
    for row in rows:
        turn_id = row.turn or 'preamble'
        group = by_id.get(turn_id)
        if group is None:
            kind = kinds.get(turn_id) or ('preamble' if turn_id == 'preamble' else
                                          'command' if row.label == 'command' else 'prompt')
            group = by_id[turn_id] = (turn_id, kind, [])
            result.append(group)
        group[2].append(row)
    return result


def _content(row) -> bool:
    """Whether a row of a prompt turn holds conversation: not what a compaction added, a command's row or its
    caveat, nor a row without content (system rows, attachments other than a queued prompt are classified out)."""
    if row.data is None or row.label in ('compaction', 'command', 'command_output', 'meta'):
        return False
    return not (row.label == 'injected' and _text_blob(row.data).lstrip().startswith(CAVEAT))


def _joined(rest) -> list:
    """The prompts Claude answered together with the turn's own: user rows mv2 labels mid_turn before the turn's first
    reply. Claude stores each as its own row and sends them in one request; a queued steer is an attachment, and stays a
    leaf."""
    found = []
    for row in rest:
        kind = (row.data or {}).get('type')
        if kind == 'assistant':
            break
        if kind == 'user' and row.label == 'mid_turn':
            found.append(row)
    return found


def _prompt(rows) -> Leaf | None:
    """The turn's prompt: one leaf for all the prompts it holds, each kept word for word as a part of its own."""
    leaves = [leaf for leaf in (classify(row.data) for row in rows if row.data is not None) if leaf is not None]
    if len(leaves) <= 1:
        return leaves[0] if leaves else None
    parts = [{'text': leaf.content.get('text', '') or '', 'images': leaf.content.get('images', 0)} for leaf in leaves]
    return Leaf(leaves[0].kind, tuple(ref for leaf in leaves for ref in leaf.refs), sum(leaf.tokens for leaf in leaves),
                leaves[0].preview, {'text': '\n\n'.join(part['text'] for part in parts if part['text']), 'parts': parts,
                                    'images': sum(part['images'] for part in parts)},
                images=sum(leaf.images for leaf in leaves))


def _turn(turn_id, prompt, rest) -> Turn:
    """A prompt turn (or the preamble, or Claude's summary): its prompt rows' leaf, then its content's leaves. Prompts
    Claude answered together with the turn's own are part of its prompt, never summarized. `pieces` says how many turns
    mv2 made of it before it grouped them so: one per prompt, or none for a scheduled task's firing, which was part of
    the turn before."""
    joined = _joined(rest) if prompt is not None else []
    rest = [row for row in rest if not any(row is other for other in joined)]
    content = [row for row in rest if _content(row)]
    estimates = thinking_estimates([row.data for row in ([prompt] if prompt is not None else []) + joined + content])
    leaves = [leaf for leaf in (classify(row.data) for row in content) if leaf is not None]
    turn = Turn(turn_id, _prompt([prompt, *joined]) if prompt is not None else None, pair_tools(leaves),
                omitted=sum(estimates.values()),
                pieces=0 if _was_inside(prompt) else 1 + len(joined))
    discount_evictable(turn.leaves)
    return turn


def _was_inside(prompt) -> bool:
    """Whether mv2 read this prompt as part of the turn before until it made a scheduled task's firing a turn of its
    own: Claude stored the firing's prompt hidden and without an origin (a visible /loop prompt, or one with an origin,
    was a turn already)."""
    data = (prompt.data or {}) if prompt is not None else {}
    return getattr(prompt, 'source', None) == 'schedule' and bool(data.get('isMeta')) and not data.get('origin')


def _caveat(row) -> bool:
    """Whether a row is the caveat Claude stores before a command it ran locally."""
    return row.data is not None and _text_blob(row.data).lstrip().startswith(CAVEAT)


def _unrecorded_run(found, outputs) -> bool:
    """Whether a run of a command with conversation subcommands was stored without its arguments and its output
    reached the model. Claude Code 2.1.332 stores "/multiverse inbox" as a bare /multiverse, so the inbox read
    looks like the catalog, a list or a <name> run; all reached the model, so all are kept. Output Claude marked
    display-only never did."""
    name, args = found
    return (name in CONVERSATION and not args.strip()
            and any(not (row.data or {}).get('isDisplayOnly') for row in outputs))


def _command_turn(turn_id, members) -> Turn:
    """A command's run. A /multiverse inbox or send run is a turn of its own, its command row the prompt and its
    recorded output the leaves. A display-only command (/compact, /context, ...), and any command Claude ran
    locally (a system row, or one its caveat comes before), is dropped. A command typed as a user row that is
    neither ("/rename better") stays a turn: Claude may have taken it as a prompt.

    The command row is the first that names a command, past Claude's caveat: mv2 starts a local command's turn at
    the caveat (from queued-turn-events), before that at the command row, with the caveat left in the turn before.
    So only a caveat before the command row is its own: one after it is the next command's. A turn of only its
    caveat (read before Claude stored the command row) is a local run too, never a prompt of the caveat's text."""
    named = next((row for row in members if not _caveat(row) and row.data is not None
                  and _invocation(_text_blob(row.data))), None)
    first = named or next((row for row in members if not _caveat(row)), members[0])
    at = next(index for index, row in enumerate(members) if row is first)
    text = _text_blob(first.data or {})
    found = _invocation(text) or ('', '')
    local = (first.kind.startswith('system') or any(_caveat(row) for row in members[:at])
             or (named is None and any(_caveat(row) for row in members)))
    # Its output, without caveats or another command's rows (Claude 2.1.287 stored a /compact typed next under the
    # same promptId, which mv2 then labels this command's output).
    outputs = [row for row in members[at + 1:] if row.label == 'command_output' and row.data is not None
               and not _text_blob(row.data).lstrip().startswith((CAVEAT, '<command-name>'))]
    conversation = conversation_command(*found) or _unrecorded_run(found, outputs)
    if not conversation and (display_only(*found) or local):
        turn = Turn(turn_id, None, [])
        named = found[0] if found[0] in SKIP_COMMANDS or found[0] not in CONVERSATION else ' '.join(part for part in found if part)
        turn.dropped = f'the display-only command {named or "(unnamed)"}'
        return turn
    if not conversation:  # typed, and maybe a prompt: read as one
        return _turn(turn_id, first, outputs)
    return Turn(turn_id, _command_leaf(first.data, text) if first.data is not None else None,
                [_command_leaf(row.data, _text_blob(row.data)) for row in outputs])


def turns(rows, summary=None, kinds=None, ours=frozenset()) -> list[Turn]:
    """The conversation's turns, oldest first, from mv2's history read (api.Row in history order), without the rows
    any compaction added. `summary` is RowPage.summary: Claude's own summary, named when something before it was never
    stored or is gone. It is then the only record of that, so it is a turn of its own, first, its text the prompt and
    kept verbatim, wherever mv2's grouping put the row: in the preamble, or in the /compact command turn whose run
    Claude's compaction answered (the history keeps that typed /compact, and a command takes the compaction rows
    written while it is the latest turn). The rows of no prompt after it are its leaves. What is still stored from
    before it comes next, though the summary covers that too: the rest of a turn whose prompt is missing can't come
    first, or the conversation would open with a reply to nothing. `kinds` maps mv2's turn IDs to their kind (prompt,
    command, preamble). `ours` are the rows our own installs wrote, by their records: they are left out before turns
    are gathered, whatever mv2 labels them, so a turn mv2 opened at one keeps only the rows that are not ours
    (Claude's own /compact rows, stored after them)."""
    if ours:
        rows = [row for row in rows if row.ref not in ours]
    head = next((row for row in rows if summary is not None and row.ref == summary), None)
    place = {id(row): position for position, row in enumerate(rows)}
    result, lead = [], []
    for turn_id, kind, members in groups(rows, kinds or {}):
        if head is not None:
            members = [row for row in members if row is not head]
        if kind == 'command':
            result.append(_command_turn(turn_id, members))
        elif kind == 'preamble':
            if head is None:
                result.append(_turn('preamble', None, members))
            else:
                lead.append(_turn(summary, head, [row for row in members if place[id(row)] > place[id(head)]]))
                lead.append(_turn('preamble', None, [row for row in members if place[id(row)] < place[id(head)]]))
        else:
            result.append(_turn(turn_id, members[0], members[1:]))
    if head is not None and not lead:  # no rows of no prompt: the summary alone
        lead.append(_turn(summary, head, []))
    return [turn for turn in lead + result if turn.prompt is not None or turn.leaves or turn.omitted or turn.dropped]


def live_tip(rows, handles) -> str | None:
    """The row to read the live session's history from, or None when `rows`, the history from the newest row, is it.
    `handles` are the messages session.compact offers: every assistant row of the live session and every user row not
    marked isMeta or isVirtual (2.1.337's source, 2.1.346 live), no other. So what Claude stored after the last one is
    live too (an inbox run's system rows, a message that arrived mid-turn, /context's output), up to a row it would have
    offered and didn't: the session rewound it away. A rewind goes to a message of the person's, a prompt, a shell
    command or one that arrived mid-turn, never to a system row, so a mid-turn message before that row went with it.
    Only one stored as an attachment counts here: a prompt Claude answered together with the running one is a user row,
    labelled mid_turn by mv2, and Claude offers it like any prompt."""
    refs = [row.ref for row in rows]
    tip, arrived = handles[-1], None  # arrived: the row before the first mid-turn message
    if tip not in refs:  # on another branch, or never stored
        return tip
    offered = set(handles)
    for row in rows[refs.index(tip) + 1:]:
        unsaid = row.kind == 'user' and row.data is not None and (row.data.get('isMeta') or row.data.get('isVirtual'))
        if row.kind in ('user', 'assistant') and row.ref not in offered and not unsaid:
            return arrived or tip
        if row.label == 'mid_turn' and row.kind not in ('user', 'assistant'):  # a prompt Claude answered with the
            arrived = arrived or tip  # running one is caught above when rewound, and is live when Claude doesn't offer it
        tip = row.ref or tip
    return None


def _claudes_own(path: list[dict], index: int, rows: dict) -> bool:
    """Whether the boundary at path[index] is Claude's own: its summary is the first isCompactSummary row whose
    parent chain reaches the boundary through attachment rows only (mv2's rule; Claude 2.1.319 stored instructions,
    session_context and date attachments between them), never through a user, assistant or system row. A later
    boundary ends the search, so a later compaction's summary is never taken for this one."""
    boundary = path[index]['uuid']
    for later in path[index + 1:]:
        if is_boundary(later):
            return False
        if not later.get('isCompactSummary'):
            continue
        parent, seen = later.get('parentUuid'), set()
        while parent and parent != boundary and parent not in seen:
            seen.add(parent)
            row = rows.get(parent)
            if row is None or row.get('type') != 'attachment':
                break
            parent = row.get('parentUuid')
        if parent == boundary:
            return True
    return False


def _tool_ids(row: dict) -> list:
    message = row.get('message')
    content = message.get('content') if isinstance(message, dict) else None
    return [block.get('id') if block.get('type') == 'tool_use' else block.get('tool_use_id')
            for block in (content if isinstance(content, list) else [])
            if isinstance(block, dict) and block.get('type') in ('tool_use', 'tool_result')]


def delivered(row: dict, message: dict | None) -> bool:
    """Whether a row stored after our boundary is the message the install delivered there: the same role, no origin
    (Claude stamps one on every message a person or a peer sends), the same tool calls or results by ID, and the
    delivered text or part of it (mv2's mod unwraps a tagged message it is handed again); a row with no text only
    where the message had none. Two messages stored as one hold more than either."""
    if message is None or row.get('origin'):
        return False
    if (row.get('type') == 'user') != (message.get('role') == 'user'):
        return False
    tools = (message.get('toolUses') or []) + (message.get('toolResults') or [])
    if _tool_ids(row) != [tool.get('tool_use_id') for tool in tools if isinstance(tool, dict)]:
        return False
    blob, text = _text_blob(row), message.get('text') or ''
    return blob in text if blob else not text


def unrecorded_boundaries(path: list[dict], recorded: set[str]) -> list[dict]:
    """Our compaction boundaries with no install record, each with the user and assistant rows after it.

    `path` is the history as stored rows, in history order. Claude's own boundaries are followed by its summary,
    perhaps after attachment rows (_claudes_own), or record kept rows.
    """
    found = []
    rows = {row.get('uuid'): row for row in path if row.get('uuid')}
    for index, row in enumerate(path):
        if is_boundary(row) and row['uuid'] not in recorded:
            if not _claudes_own(path, index, rows) and not (row.get('compactMetadata') or {}).get('preservedMessages'):
                # Each installed message is stored as one user or assistant row; Claude may put
                # attachment and system rows between them.
                after = [later for later in path[index + 1:] if later.get('type') in ('user', 'assistant')]
                found.append({'boundary': row, 'after': after})
    return found
