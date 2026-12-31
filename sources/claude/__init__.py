"""Claude's implementation of the compaction protocol (multiverse.compaction.protocol).

- turns()   reads the agent's transcript through mv2 (plugin API 1.14: its
            history read and labels, across every compaction), leaving out
            rows a compaction added.
- completed() is mv2's: a turn has ended once Claude stored its end (or a
            later turn). The mod's turn-end marker (when the turn ended, in
            milliseconds) only says which turns `storing()` waits for.
- merge()   runs one merge step through mv2's one-shot run (harness.run_once).
- render()  builds the messages the multiverse mod's `session.compact` hook returns.
Which rows an install added is read back from the transcript: Claude writes
the compaction's boundary, then one row per message the install returned. Each
install is recorded in `installed.jsonl` the first time it is read.

The mod triggers an install from the session's own `/compact`; see
`mod/hooks/compaction.ts`.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time

from multiverse.plugins import api

from ...engine.build import Cancelled
from ...engine.pipeline import CompactionError, Uncovered
from ...engine import regroup
from ...engine.protocol import MergeError
from ...engine.store import Store, ensure
from . import merge as merging
from . import render as rendering
from . import transcript


def _moment(text) -> datetime | None:
    """A stored row's timestamp, or None."""
    try:
        return datetime.fromisoformat(text) if isinstance(text, str) else None
    except ValueError:
        return None


class TranscriptError(CompactionError, ValueError):
    pass


# Page sizes for mv2's transcript reads: its largest.
TURNS_PER_PAGE, ROWS_PER_PAGE, PAGE_BYTES = 500, 2000, 16 << 20
# Times one transcript read starts over when the history itself changed under it, before it fails.
READS = 3
# How long a read mv2 refuses for a moment (TranscriptUnavailable.retry: another agent's session record being written;
# its reader never waits for that lock) is tried again. With many agents at work such moments are frequent; a
# compaction can wait, so GOAT is patient.
BUSY_SECONDS = 60.0
BUSY_FIRST_WAIT, BUSY_LONGEST_WAIT = 0.1, 2.0
_clock = time.monotonic


def _wait(event, seconds) -> bool:
    """Wait between tries; True when the compaction was cancelled meanwhile."""
    return event.wait(seconds)

# Claude's builder settings where the settings file gives none. Sonnet 5.5 builds;
# Sonnet 4.6 (which refused nothing in testing but builds nearly flat trees)
# takes over a turn Sonnet 5.5's safeguards still flag: the default fallback, also
# where the file says null (false: none). A universe whose models leave it out
# skips it without a note. claude_max_retries (the builder's
# transport_retries, stored under Claude's own name so an older GOAT reads it
# too) is Claude Code's quick retries inside each call (CLAUDE_CODE_MAX_RETRIES).
DEFAULT_FALLBACK = 'claude-sonnet-4-6'
BUILDER_DEFAULTS = {'model': 'sonnet', 'fallback_model': DEFAULT_FALLBACK, 'effort': 'medium',
                    'claude_max_retries': 3}


# Claude Code's own quick retries of a failed request (CLAUDE_CODE_MAX_RETRIES) take 0 to 15.
TRANSPORT_RETRIES = (0, 15)


class NotTaken(ValueError):
    """A model Claude can't use for this provider, or an effort it doesn't offer: mv2's reason."""


LONG_CONTEXT = '[1m]'  # Claude's suffix for a model's long context window: the same model in mv2's catalog


def _takes_none(harness, model):
    """Whether mv2's catalog lists `model` (an ID harness.check resolved) with no efforts at all. A model that takes
    efforts but has no default also checks with effort None, so the catalog decides, not that."""
    ident = model[:-len(LONG_CONTEXT)] if isinstance(model, str) and model.endswith(LONG_CONTEXT) else model
    listed = next((entry for entry in harness.models().models if entry.id == ident), None)
    return listed is not None and not listed.efforts


def effort_for(harness, model, effort):
    """The effort a run of `model` uses: `effort`, or None for a model that takes no effort at all (`sonnet` where a
    provider serves it as claude-sonnet-4-5), which then builds without one, as it did when Claude ignored the
    flag. Raises NotTaken with mv2's reason for a model that can't be used, or an effort a model that takes efforts
    doesn't offer. harness.check's own errors (access denied, models unreadable) pass through."""
    found = harness.check(model, effort=effort)
    if found.ok:
        return effort
    if effort is not None:
        plain = harness.check(model)
        if not plain.ok:  # the model itself can't be used here (qa-compaction: "does not take an effort" for one
            raise NotTaken(plain.reason)  # harness.json leaves out), which matters more than its effort
        if plain.verified and _takes_none(harness, plain.model):
            return None
    raise NotTaken(found.reason)


def check_builder(builder, harness=None, notes=None):
    """Raise ValueError naming the field when Claude cannot build trees with these settings. With `harness` (the
    universe's api.Harness) the model and effort are checked against the models Claude takes; without one (or when it
    can't tell), only what needs no harness. A fallback model the harness won't run never stops compaction (the model
    builds every tree it doesn't refuse): a named one is added to `notes`, the default one is skipped without a note
    (a universe whose models leave it out), and a turn the model still refuses then fails. It runs
    in capability checks and launches, so it starts nothing: transport_retries is checked against Claude's own range,
    and the run checks it again before a merge."""
    if not builder.model:
        raise ValueError('model must name a Claude model')
    if builder.options:
        raise ValueError(f'unknown Claude settings: {", ".join(sorted(builder.options))}')
    if harness is not None:
        try:
            try:
                effort_for(harness, builder.model, builder.effort)
            except NotTaken as error:
                raise ValueError(f'model {builder.model!r}: {error}') from None
            fallback = builder.fallback_model
            if fallback and fallback != builder.model and builder.fallback_named:
                try:
                    effort_for(harness, fallback, builder.effort)
                except NotTaken as error:
                    if notes is not None:
                        notes.append(f'fallback_model {fallback!r} is not used, so a turn {builder.model} refuses '
                                     f'fails instead: {error}')
        except (api.AccessDenied, api.ModelsUnavailable):
            pass  # compaction is off here, or the models can't be read now: what can be told was
    low, high = TRANSPORT_RETRIES
    retries = builder.transport_retries
    if retries is not None and (isinstance(retries, bool) or not isinstance(retries, int) or not low <= retries <= high):
        raise ValueError(f'transport_retries must be a whole number from {low} to {high}')


class ClaudeCompaction:
    harness = 'claude'
    keeps_images = False  # render() builds every message, and a built message holds only text
    builder_defaults = BUILDER_DEFAULTS

    def __init__(self, harness, session, agent=None):
        """`harness` is the agent's api.HarnessInfo, `session` its api.SessionInfo, `agent` its api.Agent (what
        reads its transcript)."""
        if not session.native_id:
            raise TranscriptError('No Claude session ID recorded for this agent')
        self.harness_info, self.session, self.agent = harness, session, agent
        self.agent_dir = Path(session.directory)
        self.store = Store(self.agent_dir)
        self.regroup_wait = True  # the update step never waits on another process's conversion (regroup.py)
        self.rows: dict = {}  # ref: api.Row with its body, for the first merge step
        self.rows_by_uuid: dict[str, dict] = {}
        self.order: list[str] = []
        self.ends: dict[str, tuple] = {}  # turn ID: (mv2's Turn.finished, when it started)
        self.gap = self.summary = self.gap_at = None
        self._runs: set[threading.Event] = set()  # each running merge's cancel event
        self._lock = threading.Lock()
        self._cancelled = False
        self._stop = threading.Event()  # cancel(): a read waiting out a busy moment stops at once
        self._images = None
        self._noted: set = set()  # (model, effort) pairs build.log has said run without the effort

    # Runs ------------------------------------------------------------------

    def _harness(self):
        """The universe's api.Harness for this agent's harness (models, checks, runs), or None without an agent."""
        return self.agent.universe.harness(self.session.harness) if self.agent is not None else None

    def check_builder(self, builder):
        check_builder(builder, self._harness())

    def fallback_problem(self, builder):
        harness = self._harness()
        fallback = builder.fallback_model
        if harness is None or not fallback:
            return None
        try:
            effort_for(harness, fallback, builder.effort)
            found, own = harness.check(fallback), harness.check(builder.model)
            if found.ok and own.ok and found.model and found.model == own.model:  # `sonnet` is Sonnet 4.6 on some providers
                return f'the backup model {fallback} is the same model as {builder.model} here'
        except NotTaken as error:
            if str(error).startswith(f'Model {fallback!r} is not allowed by'):  # mv2's words for a model harness.json leaves out
                return (f"the backup model {fallback} isn't allowed here. Add it to the models in "
                        f'harnesses/{self.harness}/harness.json')
            return f"the backup model {fallback} can't run here: {error}"
        except (api.AccessDenied, api.ModelsUnavailable):
            pass  # can't be told now: the run judges it
        return None

    def run_effort(self, model, effort):
        """The effort a run of `model` uses (effort_for), decided for every run from the routing and models that run
        sees: each run reads the harness's settings again, so an answer kept from an earlier one could apply a
        provider's "no effort" after the routing changed. `effort` itself when the models can't be read now or don't
        take it, so the run judges it and says why."""
        harness = self._harness()
        if harness is None:
            return effort
        try:
            used = effort_for(harness, model, effort)
        except (NotTaken, api.AccessDenied, api.ModelsUnavailable):
            return effort
        if used is None and effort is not None and (model, effort) not in self._noted:  # once per build: why the
            self._noted.add((model, effort))                                              # configured effort isn't used
            self.store.log(f'{model} takes no effort, so its merges run without one (effort {effort} is not used)')
        return used

    def run_images(self) -> bool:
        """Whether the run carries images (asked once)."""
        if self._images is None:
            harness = self._harness()
            self._images = bool(harness is not None and harness.run_options().images)
        return self._images

    def run_once(self, messages, **request):
        """One run under the agent's own storage (mv2 picks it, or refuses with the reason); cancel() stops it."""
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
        if not self.harness_info.bridge:
            return 'compaction needs the multiverse mod: set "inbox_bridge": true in harnesses/claude/harness.json'
        return None

    def session_id(self):
        return self.session.native_id

    def _read(self, tip, patient=True):
        """mv2's turns and history rows (api.Turn, api.Row with bodies) from `tip`, and the history page that gave the
        rows (its tip, gap and summary). Turns and rows are two reads, each in pages, and Claude may store rows
        meanwhile, its own compaction included, and without a requested tip the newest row moves with every append.
        So the first page fixes the history every later page reads, its generation and tip, and both reads describe
        that one history however much is appended. Every page must still show the same generation, tip, gap and
        summary, or the read starts over; mv2 says when the history itself changed (a rewrite, a /clear)."""
        if self.agent is None:
            raise TranscriptError('This agent has no transcript reader')
        state = lambda page: (page.generation, page.tip, page.gap, getattr(page, 'summary', None))
        changed, deadline, wait = 0, None, BUSY_FIRST_WAIT
        while True:
            try:
                found, pages, after, pinned = [], [], None, {'tip': tip}
                while True:
                    page = self.agent.transcript_turns(after=after, limit=TURNS_PER_PAGE, **pinned)
                    if not pages:  # this history, whatever is appended while it is read
                        pinned = {'generation': page.generation, 'tip': page.tip}
                    pages.append(page)
                    found += page.turns
                    if page.at_end or not page.turns:
                        break
                    after = page.next
                rows, first, after = [], None, None
                while True:
                    page = self.agent.transcript_rows(history=True, after=after, limit=ROWS_PER_PAGE,
                                                      max_bytes=PAGE_BYTES, **pinned)
                    pages.append(page)
                    first = first or page
                    rows += page.rows
                    if page.at_end or not page.rows:
                        break
                    after = page.next
                if len({state(page) for page in pages}) == 1:
                    return first, found, rows
                changed += 1
            except api.TranscriptChanged:
                changed += 1
            except api.TranscriptUnavailable as error:
                # mv2 says when trying again soon may work; anything else stays until something is fixed
                now = _clock()
                deadline = now + (BUSY_SECONDS if patient else 0) if deadline is None else deadline
                if not getattr(error, 'retry', False) or now >= deadline:
                    raise TranscriptError(f"Claude's transcript can't be read: {error}") from None
                if _wait(self._stop, min(wait, deadline - now)):
                    raise Cancelled('cancelled') from None
                wait = min(wait * 2, BUSY_LONGEST_WAIT)
                continue
            if changed >= READS:
                raise TranscriptError("Claude's transcript kept changing while it was read; try again") from None

    def turns(self, live=None, patient=True):
        """The conversation's turns from mv2's history read: from the newest row, or, when that is not where the
        live session is (`live`: the messages session.compact offers; a rewind), from where it is. `patient`: a read
        mv2 refuses for a moment is tried again for up to BUSY_SECONDS (else it fails at once); cancel() stops the
        waiting."""
        handles = [entry.get('handle') for entry in live or [] if isinstance(entry, dict) and entry.get('handle')]
        page, found, rows = self._read(None, patient)
        tip = transcript.live_tip(rows, handles) if handles else None
        if tip is not None:
            page, found, rows = self._read(tip, patient)
        unreadable = [row.ref for row in rows if row.data is None and row.label not in ('meta', 'compaction')]
        if unreadable:  # mv2 leaves out a body over 16 MiB: the turn it belongs to can't be told whole
            raise TranscriptError(f"Claude's transcript has a row too large to read ({unreadable[0]}), so its turn "
                                  'cannot be compacted')
        if tip is not None and page.tip != tip:
            self.store.log(f'read the history from its newest row: the live tip {tip} is not stored')
        self.gap = page.gap
        # The first row stored after the gap: when Claude's record picks up again.
        after_gap = next((row for row in rows if page.gap and (row.data or {}).get('parentUuid') == page.gap), None)
        self.gap_at = _moment(after_gap.at) if after_gap is not None else None
        self.rows = {row.ref: row for row in rows if row.ref and row.data is not None}
        self.rows_by_uuid = {ref: row.data for ref, row in self.rows.items()}
        self.order = [row.ref for row in rows if row.ref]
        records = self.store.installed()
        records += self._record_installs([row.data for row in rows if row.data is not None], records)
        # What our installs wrote is never read back as conversation, whatever mv2 labels it: a delivered command
        # run (<command-name>...) reads as a command to mv2, and would be installed again at every compaction.
        ours = frozenset(entry.get('uuid') for record in records for entry in record.get('rows') or [])
        self.summary = page.summary
        result = transcript.turns(rows, self.summary, {turn.id: turn.kind for turn in found}, ours)
        self.ends = {turn.id: (turn.finished, _moment(turn.at)) for turn in found}
        self._rekey(result)
        if not self.store.gone:
            # Once: what was built while mv2 grouped turns differently carries over to how it groups them now. A
            # failure is the read's: building on would rebuild what was built (the user, 2026-12-31).
            converted = regroup.convert(self.store, result, wait=self.regroup_wait)
            if converted is not None and self.regroup_wait:  # at first use: an update may have left it unfinished
                from ... import support
                support.settled(self.agent_dir.parents[2])
            result = regroup.apply(self.store, result)
        return result

    def _rekey(self, turns):
        """Move trees and failures from the IDs GOAT gave turns before mv2 read its transcripts (a prompt turn's
        promptId; 'turn-0' for rows before the first prompt) to mv2's (its prompt row's uuid; 'preamble')."""
        moves = {}
        for turn in turns:
            if turn.id == 'preamble':
                moves['turn-0'] = turn.id
            elif turn.prompt is not None and turn.prompt.refs:
                former = (self.rows_by_uuid.get(turn.prompt.refs[0]) or {}).get('promptId')
                if former and former != turn.id:
                    moves[former] = turn.id
        if moves:
            self.store.rekey(moves)

    def verify(self, offered):
        """Uncovered when Claude's transcript does not cover the live session: a row whose parent it never
        stored (its writes failed for a while), or a message the session.compact hook offers that the
        transcript's conversation does not hold. Such a record stays that way, so the failure says what would let
        the session compact again."""
        way_out = (f'; tree compaction cannot compact this session until it starts a new conversation (/clear), or '
                   f'until tree compaction is turned off for the {self.session.harness} harness')
        if self.gap:
            when = f' before {self.gap_at.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC' if self.gap_at else ''
            raise Uncovered(f"Claude's transcript is missing part of this conversation (a row it never stored{when}, "
                            f'as when its writes failed){way_out}')
        walked = set(self.order)
        missing = [entry.get('handle') for entry in offered or []
                   if isinstance(entry, dict) and entry.get('handle') and entry.get('handle') not in walked]
        if missing:
            raise Uncovered(f"Claude's transcript is missing {len(missing)} of this session's messages (as when its "
                            f'writes failed){way_out}')

    def _finished(self, turn) -> bool:
        """Whether Claude has stored the whole turn: mv2's Turn.finished (its end row, or a later turn stored; a
        command once its output is). Turns mv2 doesn't group (the preamble, Claude's summary) are history."""
        if turn.id in self.ends:
            return self.ends[turn.id][0] is True
        return turn.id in ('preamble', self.summary)  # else stored after the turn list was read: still running

    def _ended(self, turns, marker):
        """The turns the marker says have ended: those started before the turn end it gives; without a marker,
        all but the newest, which may still be running."""
        try:
            ended = datetime.fromtimestamp(int(marker) / 1000, timezone.utc)
        except (TypeError, ValueError, OverflowError):
            return turns[:-1]
        found = []
        for turn in turns:
            started = self.ends.get(turn.id, (None, None))[1]
            if started is not None and started > ended:
                break
            found.append(turn)
        return found

    def ended(self, turns, marker):
        return self._ended(turns, marker)

    def completed(self, turns, marker):
        """The turns Claude has stored in full (see _finished)."""
        return [turn for turn in turns if self._finished(turn)]

    def storing(self, turns, marker):
        """Whether a turn the marker says has ended is still being written to the transcript."""
        return any(not self._finished(turn) for turn in self._ended(turns, marker))

    def merge(self, turn, frontier, builder):
        return merging.run(self, turn, frontier, builder)

    def summarize(self, parts, instruction, system, builder):
        return merging.summarize(self, parts, instruction, system, builder)

    def render(self, turns, frontiers, offered, images, summaries=()):
        return rendering.render(turns, frontiers, summaries)

    # Recovery ------------------------------------------------------------------

    def _record_installs(self, path, records) -> list[dict]:
        """Records of our installs not yet recorded, read from the history (`path`, stored rows in history order).

        An install saves its payload, then Claude writes a boundary and one row
        per message: the newest payload saved before the boundary says how many
        rows follow it and what each stands for. mv2 labels those rows
        compaction either way, so a boundary with no payload to match is only
        logged.
        """
        recorded = {record.get('boundary') for record in records}
        used = {record.get('install') for record in records}
        recovered = []
        for found in transcript.unrecorded_boundaries(path, recorded):
            boundary = found['boundary']
            payload = self._payload_before(boundary.get('timestamp') or '', used)
            if payload is None or len(found['after']) < payload.get('count', 0) or not payload.get('count'):
                self.store.log(f'no install record matches the compaction at {boundary.get("timestamp")} '
                               f'(row {boundary["uuid"]})')
                continue
            # Every row recorded here is left out of what GOAT reads, so only the messages it delivered count: from
            # the first row that isn't one (a person's row among them, two stored as one), nothing more is recorded.
            messages, entries = payload.get('messages') or [], []
            for index, (row, source) in enumerate(zip(found['after'][:payload['count']], payload.get('sources') or [])):
                if messages and not transcript.delivered(row, messages[index] if index < len(messages) else None):
                    self.store.log(f'install {payload["install_id"]}: row {row["uuid"]} is not the message it delivered '
                                   f'there; recorded the {index} rows before it')
                    break
                entries.append({'uuid': row['uuid'], 'stands_for': source.get('stands_for')})
            record = {'install': payload['install_id'], 'boundary': boundary['uuid'], 'rows': entries}
            self.store.add_installed(record)
            self.store.log(f'recorded install {payload["install_id"]}: {len(entries)} rows after boundary {boundary["uuid"]}')
            used.add(payload['install_id'])
            recovered.append(record)
        return recovered

    def _payload_before(self, timestamp: str, used: set) -> dict | None:
        try:
            boundary = datetime.fromisoformat(timestamp)
        except ValueError:
            return None
        best, best_at = None, None
        for path in (self.store.directory / 'installs').glob('*.json'):
            try:
                payload = json.loads(path.read_text())
                created = datetime.fromisoformat(payload['created_at'])
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if payload.get('install_id') in used or created > boundary:
                continue
            if best_at is None or created > best_at:
                best, best_at = payload, created
        return best
