"""Claude's implementation of the compaction protocol (multiverse.compaction.protocol).

- turns()   reads the agent's transcript through mv2 (plugin API 1.14: its
            history read and labels, across every compaction), leaving out
            rows a compaction added.
- completed() is mv2's: a turn has ended once Claude stored its end (or a
            later turn). The mod's turn-end marker (when the turn ended, in
            milliseconds) only says which turns `storing()` waits for.
- merge()   runs one merge step through `claude -p` over a synthetic session.
- render()  builds the messages the multiverse mod's `session.compact` hook returns.
Which rows an install added is read back from the transcript: Claude writes
the compaction's boundary, then one row per message the install returned. Each
install is recorded in `installed.jsonl` the first time it is read.

The mod triggers an install from the session's own `/compact`; see
`mod/hooks/compaction.ts`.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import threading
import unicodedata

from multiverse.plugins import api

from ...engine.pipeline import CompactionError, HandOver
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

# Claude Code's --effort levels.
EFFORTS = ('low', 'medium', 'high', 'xhigh', 'max')
# Claude's builder settings where the settings file gives none. Sonnet 5.5 builds;
# Sonnet 4.6 (which refused nothing in testing but builds nearly flat trees)
# takes over a turn Sonnet 5.5 still refuses. claude_max_retries is Claude
# Code's own quick retries inside each call (CLAUDE_CODE_MAX_RETRIES), before ours.
BUILDER_DEFAULTS = {'model': 'sonnet', 'fallback_model': 'claude-sonnet-4-6', 'effort': 'medium',
                    'claude_max_retries': 3}


def check_builder(builder):
    """Raise ValueError naming the field when Claude cannot build trees with these settings."""
    if not builder.model:
        raise ValueError('model must name a Claude model')
    if builder.effort not in EFFORTS:
        raise ValueError(f'effort must be one of {", ".join(EFFORTS)}')
    unknown = set(builder.options) - {'claude_max_retries'}
    if unknown:
        raise ValueError(f'unknown Claude settings: {", ".join(sorted(unknown))}')
    retries = builder.options.get('claude_max_retries')
    if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= 15:
        raise ValueError('claude_max_retries must be a whole number from 0 to 15')


def project_key(path: str) -> str:
    """Claude's name for the project folder of a directory: the path NFC-normalized, each UTF-16 code unit that is
    not an ASCII letter or digit replaced by "-", as Claude (Bun) does, so a character outside the BMP gives "--".

    Claude cuts a name longer than 200 to its first 200, "-" and a hash of the path (a 31-multiplier hash of its UTF-16
    code units, in base 36; GOAT issue #1), so a merge runs where its name stays under 200 and needs no hash."""
    units = unicodedata.normalize('NFC', path).encode('utf-16-le')
    key = []
    for index in range(0, len(units), 2):
        unit = chr(units[index] | units[index + 1] << 8)
        key.append(unit if unit.isascii() and unit.isalnum() else '-')
    return ''.join(key)


class ClaudeCompaction:
    harness = 'claude'
    keeps_images = False  # render() builds every message, and a built message holds only text
    builder_defaults = BUILDER_DEFAULTS
    check_builder = staticmethod(check_builder)

    def __init__(self, harness, session, agent=None):
        """`harness` is the agent's api.HarnessInfo, `session` its api.SessionInfo, `agent` its api.Agent (what
        reads its transcript)."""
        if not session.native_id:
            raise TranscriptError('No Claude session ID recorded for this agent')
        self.harness_info, self.session, self.agent = harness, session, agent
        self.agent_dir = Path(session.directory)
        self.store = Store(self.agent_dir)
        self.rows_by_uuid: dict[str, dict] = {}
        self.order: list[str] = []
        self.ends: dict[str, tuple] = {}  # turn ID: (mv2's Turn.finished, when it started)
        self.gap = self.summary = None
        self._processes: set[subprocess.Popen] = set()
        self._lock = threading.Lock()
        self._cancelled = False

    # Paths and process control --------------------------------------------

    def claude_home(self) -> Path:
        """Claude's data directory (CLAUDE_CONFIG_DIR, else ~/.claude), where its transcripts are: the one mv2
        recorded for the agent's launches.

        Without a record (an agent launched before mv2 recorded it, until its next resume), the agent's own
        session (its turn-end builder, /compact) inherits what its launch used, so it is read from there; anywhere
        else (a shell, the dashboard) there is no way to tell, and it fails with the reason."""
        if self.harness_info.home is not None:
            return Path(self.harness_info.home)
        if self._own_session():
            return self._inherited_home()
        raise TranscriptError("mv2 has no record of the Claude data directory this agent's launches use, so outside "
                              "its session it can't tell where its transcript is: compact from the agent's own "
                              'session (/compact), or resume the agent once')

    def _own_session(self) -> bool:
        """Whether this runs inside the agent's own session, whose environment is the one its launch used."""
        here = os.environ.get('MV2_AGENT_DIR')
        return bool(here) and os.path.realpath(here) == os.path.realpath(self.agent_dir)

    def _inherited_home(self) -> Path:
        """Claude's data directory as this session's environment names it, the way Claude finds it: CLAUDE_CONFIG_DIR,
        a relative value against the agent's workspace (where its launch set it), else HOME/.claude when unset or
        empty."""
        inherited = os.environ.get('CLAUDE_CONFIG_DIR')
        if not inherited:
            return Path(os.path.expanduser('~')) / '.claude'
        if os.path.isabs(inherited):
            return Path(inherited)
        workspace = getattr(self.session, 'workspace', None)
        if not (isinstance(workspace, str) and os.path.isabs(workspace)):
            raise TranscriptError("this agent's CLAUDE_CONFIG_DIR is relative and mv2 has no record of the directory "
                                  'it was set from')
        return Path(os.path.normpath(os.path.join(workspace, inherited)))

    def merge_storage(self) -> dict | None:
        """The Claude storage variables a merge replays (merge.environment): mv2's record of the agent's launches.

        Without a record (an agent launched before mv2 recorded it, until its next resume), the environment is
        the agent's own only inside its session (its turn-end builder, /compact), which inherits what its launch
        used; anywhere else (a shell, the dashboard) a merge can't tell which Claude config and login to use, so
        it fails with the reason."""
        storage = getattr(self.harness_info, 'storage', None)
        if isinstance(storage, dict):
            return dict(storage)  # resolved by mv2: an absolute value, or unset or empty with the launch's HOME
        if self._own_session():
            inherited = os.environ.get('CLAUDE_CONFIG_DIR')
            if inherited and not os.path.isabs(inherited):  # it was set from the launch directory, not the merge's
                try:
                    return {'CLAUDE_CONFIG_DIR': str(self._inherited_home())}
                except TranscriptError as error:
                    raise MergeError('failed', str(error)) from error
            return None  # the store claude_home() reads: inherited as is
        raise MergeError('failed', "mv2 has no record of the Claude config this agent's launches use, so a build "
                                   "outside its session can't tell which to use: let the agent build it (its turn "
                                   'ends, /compact), or resume the agent once')

    def work_directory(self, call=None) -> Path:
        """The working directory of a merge call: ~/.multiverse/runs/compaction/<agent>/<call>, a Claude project of
        its own that merging.run removes with Claude's folder for it once the call is done (the agent's folder too,
        once empty), so nothing outlives the agent. Without `call`, the agent's folder.

        Claude names a project folder after its working directory and cuts a name longer than 200 characters to its
        first 200 plus a hash, so the session written for a merge must sit under a path short enough never to be
        cut: an agent's own folder, deep in a project or a subverse, can run past 200, and Claude then finds no
        session. Outside every project, no project's CLAUDE.md lies above it either."""
        self.store._writable()  # never build for an agent that is gone
        path = Path(os.path.expanduser('~')) / '.multiverse' / 'runs' / 'compaction' / self.agent_dir.name
        if call is not None:
            path = path / call
        ensure(path)
        path = path.resolve()
        if len(project_key(str(path))) > 200:
            raise MergeError('failed', f'the merge folder {path} is longer than Claude keeps a project name '
                                       '(200 characters), so Claude could not find its session')
        return path

    def executable(self) -> str:
        return self.harness_info.executable

    def unset_env(self) -> tuple[str, ...]:
        return tuple(self.harness_info.unset_env)

    def harness_env(self) -> dict[str, str]:
        """The harness's own variables (its settings' `env`: an endpoint or an account, say)."""
        env = self.harness_info.settings.get('env')
        return {str(key): str(value) for key, value in env.items()} if isinstance(env, dict) else {}

    def call(self, argv, cwd, env, timeout):
        """Run one Claude call; `cancel()` from another thread stops it."""
        with self._lock:
            if self._cancelled:
                return 1, '', 'cancelled'
            process = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True)
            self._processes.add(process)
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            return 1, '', f'timed out after {timeout} s'
        finally:
            with self._lock:
                self._processes.discard(process)
        return process.returncode, stdout, stderr

    def cancel(self):
        with self._lock:
            self._cancelled = True
            for process in self._processes:
                try:
                    process.terminate()
                except OSError:
                    pass

    # Protocol ----------------------------------------------------------------

    def unavailable(self):
        if not self.harness_info.bridge:
            return 'compaction needs the multiverse mod: set "inbox_bridge": true in harnesses/claude/harness.json'
        return None

    def session_id(self):
        return self.session.native_id

    def _read(self, tip):
        """mv2's turns and history rows (api.Turn, api.Row with bodies) from `tip`, and the first turn page."""
        if self.agent is None:
            raise TranscriptError('This agent has no transcript reader')
        for attempt in (1, 2):
            try:
                first, found, after = None, [], None
                while True:
                    page = self.agent.transcript_turns(after=after, limit=TURNS_PER_PAGE, tip=tip)
                    first = first or page
                    found += page.turns
                    if page.at_end or not page.turns:
                        break
                    after = page.next
                rows = list(self.agent.iter_transcript_rows(history=True, tip=tip, limit=ROWS_PER_PAGE,
                                                            max_bytes=PAGE_BYTES))
                return first, found, rows
            except api.TranscriptChanged:
                if attempt == 2:
                    raise TranscriptError("Claude's transcript kept changing while it was read; try again") from None
            except api.TranscriptUnavailable as error:
                raise TranscriptError(f"Claude's transcript can't be read: {error}") from None

    def turns(self, live=None):
        """The conversation's turns from mv2's history read: from the live session's newest message (the last
        handle session.compact offers) when given, else from the newest row."""
        handles = [entry.get('handle') for entry in live or [] if isinstance(entry, dict) and entry.get('handle')]
        tip = handles[-1] if handles else None
        page, found, rows = self._read(tip)
        unreadable = [row.ref for row in rows if row.data is None and row.label not in ('meta', 'compaction')]
        if unreadable:  # mv2 leaves out a body over 16 MiB: the turn it belongs to can't be told whole
            raise TranscriptError(f"Claude's transcript has a row too large to read ({unreadable[0]}), so its turn "
                                  'cannot be compacted')
        if tip is not None and page.tip != tip:
            self.store.log(f'read the history from its newest row: the live tip {tip} is not stored')
        self.gap = page.gap
        self.rows_by_uuid = {row.ref: row.data for row in rows if row.ref and row.data is not None}
        self.order = [row.ref for row in rows if row.ref]
        records = self.store.installed()
        self._record_installs([row.data for row in rows if row.data is not None], records)
        self.summary = page.summary
        result = transcript.turns(rows, self.summary, {turn.id: turn.kind for turn in found})
        self.ends = {turn.id: (turn.finished, _moment(turn.at)) for turn in found}
        self._rekey(result)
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
        """HandOver when Claude's transcript does not cover the live session: a row whose parent it never
        stored (its writes failed for a while), or a message the session.compact hook offers that the
        transcript's conversation does not hold."""
        if self.gap:
            raise HandOver("Claude's transcript is missing part of this conversation (a row it never stored, as "
                           'when its writes failed)', session=self.session.native_id)
        walked = set(self.order)
        missing = [entry.get('handle') for entry in offered or []
                   if isinstance(entry, dict) and entry.get('handle') and entry.get('handle') not in walked]
        if missing:
            raise HandOver(f"Claude's transcript is missing {len(missing)} of this session's messages (as when its "
                           'writes failed)', session=self.session.native_id)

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

    def completed(self, turns, marker):
        """The turns Claude has stored in full (see _finished)."""
        return [turn for turn in turns if self._finished(turn)]

    def storing(self, turns, marker):
        """Whether a turn the marker says has ended is still being written to the transcript."""
        return any(not self._finished(turn) for turn in self._ended(turns, marker))

    def merge(self, turn, frontier, builder):
        return merging.run(self, turn, frontier, builder)

    def render(self, turns, frontiers, offered, images):
        return rendering.render(turns, frontiers)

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
            entries = [{'uuid': row['uuid'], 'stands_for': source.get('stands_for')}
                       for row, source in zip(found['after'][:payload['count']], payload.get('sources') or [])]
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
