"""The compaction plugin's helper actions, which harness integrations run:
`python -m multiverse.plugins run compaction ACTION --agent-dir DIR` (and, for
sessions launched before compaction became a plugin, the forwarding stub
`python -m multiverse.compaction ACTION --agent-dir DIR`).

install     compact the session now: read the install trigger's request on
            stdin (its `instructions`, the compaction command's arguments,
            are one-off scheduler settings); write progress, then each
            message, then the result as JSON lines on stdout
background  note that a turn ended (--turn-ended MARKER) and start `settle`
            in a process of its own; returns at once, printing the status
settle      wait (at most SETTLE_SECONDS) until the harness has stored the turns
            the marker ended, write the status, then build their trees when
            background building is on
status      print where the agent's compaction stands, as one JSON line: on or
            off, completed turns with their tree out of all completed turns,
            trees a compaction would still need, whether a builder runs, turns
            whose build failed (the mod's status line); --turn-ended counts the
            turns ended by then as completed
worker      the background builder itself
guard       a harness's last line of defence: refuse its own compaction (exit 2)
            while tree compaction is on for the session; allow it otherwise

These are not `mv2` commands; people use `mv2 compaction` (command.py).
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from .. import support
from . import config as settings_file
from . import levels
from .build import Build, Cancelled, Reporter, json_lines
from .pipeline import CompactionError, compact, conversation, ended_count, plan
from .store import AgentGone, Store, ensure

# A turn whose background build failed is not retried in the background for this long;
# a compaction that needs it retries it at once.
BACKGROUND_RETRY_AFTER = 3600
# How long `settle` waits for the harness to store the turns a turn end names, and how often it looks.
SETTLE_SECONDS, SETTLE_POLL = 10.0, 0.25


# The helper actions, as plugin.py registers them.
ACTIONS = ('install', 'background', 'settle', 'status', 'worker', 'guard')


def _agent(directory: str):
    directory = Path(directory).resolve()
    root = directory.parents[2] if len(directory.parents) > 2 else None
    if root is None or directory.parent.name != 'agents' or not (root / 'universe.json').is_file():
        raise ValueError(f'Not an agent directory: {directory}')
    return support.open_agent(root, directory.name)


def _plugin_off(directory: str) -> bool:
    """Whether the plugin is off in the agent's universe, known before the agent is opened: opening it through the
    API is refused once the plugin is off (no access there). Only a known "off" counts: anything else, an access
    level that cannot be read included, is left for opening the agent to report."""
    directory = Path(directory).resolve()
    if len(directory.parents) <= 2:
        return False
    try:
        return support.MV.access(directory.parents[2]) is None
    except (OSError, ValueError):
        return False


def off_reason(harness) -> str:
    return f'compaction is off for the {harness} harness in this universe'


def install(directory: str, request: dict, emit) -> int:
    """The session's compaction, streamed to the harness's hook as events, ending with `result`, `failed` or
    `unavailable` (the harness compacts on its own).

    Every failure ends as a `failed` event, whatever raised it: an install that died with nothing on stdout would
    read to the hook as mv2 refusing to run a plugin that is off, which hands /compact to the harness while the
    guard, seeing compaction on, refuses it, so nothing would compact."""
    try:
        return _install(directory, request, emit)
    except Exception as error:
        try:
            import traceback
            Store(directory).log(f'compaction crashed:\n{traceback.format_exc()}')
        except Exception:
            pass
        kind = "it cannot write its files" if isinstance(error, OSError) else 'unexpected error'
        emit({'event': 'failed', 'message': f'{kind}: {error}'})
        return 1


def _outcome(store, attempt, failed: bool) -> str:
    """Record a compaction's outcome ("/compact failed" or not) for the harness's `attempt` number: ignored once a
    newer attempt has started, whose outcome stands (a success's tail can finish after a newer attempt failed).
    'stored' (it is the newest outcome now; no number: as before), 'obsolete' (a newer attempt has started), or
    'unwritten' (the store could not take it: its folder can't be written)."""
    try:
        if not isinstance(attempt, int) or isinstance(attempt, bool):
            store.set_compact_failed(failed)
            return 'stored'
        return 'stored' if (store.mark_failed(attempt) if failed else store.clear_failed(attempt)) else 'obsolete'
    except Exception:  # bookkeeping never turns a compaction into a crash
        return 'unwritten'


class Unstored:
    """A failure of `attempt` whose outcome could not be stored: the item says "/compact failed" unless a newer
    attempt is on record when it is written, under the item lock (then its stored outcome stands)."""

    def __init__(self, attempt):
        self.attempt = attempt

    def resolve(self, known: dict) -> bool:
        latest = known.get('attempt')
        if (isinstance(self.attempt, int) and not isinstance(self.attempt, bool) and isinstance(latest, int)
                and self.attempt < latest):
            return bool(known.get('compact_failed'))
        return True


def _failed_now(store, compact_failed, known=None):
    """`compact_failed` as the item shows it, decided under the item lock: an Unstored failure against the stored
    status read now; anything else as given."""
    if not isinstance(compact_failed, Unstored):
        return compact_failed
    if known is None:
        try:
            known = store.status()
        except Exception:
            known = {}
    return compact_failed.resolve(known)


def _shown_failed(store, attempt, outcome: str):
    """What a failure's status-line write passes as `compact_failed`: None, the stored flag read when the item is
    written (the newest attempt's outcome, which an older attempt never repaints), unless its own outcome could not
    be stored; then Unstored, so the item still says so unless a newer attempt is on record when it is written."""
    return Unstored(attempt) if outcome == 'unwritten' else None


def _install(directory: str, request: dict, emit) -> int:
    agent = None
    attempt = request.get('attempt')  # the harness's number for this attempt: see Store.mark_failed

    def fail(message, settings_error=None):
        emit({'event': 'failed', 'message': message})
        _quietly(Store(directory).log, f'compaction failed: {message}')
        shown = _shown_failed(Store(directory), attempt, _outcome(Store(directory), attempt, True))
        if settings_error is not None:  # its settings can't run a compaction: the status line says so at once
            _quietly(_cannot_run, directory, settings_error, lambda event: None, shown)
        elif agent is not None:  # even when its flag could not be stored (its folder can't be written)
            _quietly(status, agent, lambda event: None, False, None, None, shown)
        return 1

    def unavailable(message):
        # Tree compaction is off for this session now: the harness compacts on its own (the guard lets it).
        emit({'event': 'unavailable', 'message': message})
        try:
            Store(directory).log(f'compaction unavailable: {message}')
        except Exception:  # said above; the log is best effort
            pass
        return 0

    try:
        agent = _agent(directory)
    except settings_file.NotConverted as error:  # not converted yet: it acts as off
        return unavailable(str(error))
    except settings_file.Unusable as error:  # on, but its settings can't run a compaction now: fail, never hand over
        return fail(f'{error}; fix it, or turn tree compaction off for this harness to let it compact on its own',
                    settings_error=error)
    except (OSError, ValueError, KeyError, CompactionError) as error:
        return fail(str(error))
    _quietly(agent.store.note_attempt, attempt)  # before the lock: one waiting on it is already the newest
    if not agent.settings.enabled:
        return unavailable(off_reason(agent.harness))
    short = support.short_of_rewrite(agent.root)
    if short:  # on, but not allowed to replace the history here: fail, and never hand over to the harness's own
        return fail(short)
    try:
        changes = settings_file.parse_arguments(request.get('instructions'))
        if changes:
            agent.schedule(changes)  # refuse an impossible combination before any work
    except ValueError as error:
        return fail(f'the compaction command\'s arguments: {error}')
    store = agent.store
    try:
        held = store.install_lock()
    except AgentGone as error:
        return fail(str(error))
    except OSError as error:  # its own folder cannot be written: EACCES, a full disk
        return fail(f"it cannot write its files: {error}")
    if held is None:
        return fail('another compaction of this session is already running')
    cancel = threading.Event()

    def stop(signum, frame):
        cancel.set()
        agent.source.cancel()

    reporter = Reporter(store, emit)
    with _signals(stop), held:
        _quietly(store.set_activity, {'phase': 'compacting', 'trigger': request.get('trigger')})
        try:
            payload, stats = compact(agent, request.get('offered'), reporter, cancel, changes,
                                     session=request.get('session'))
            install_id, path = store.save_install({**payload, 'stats': stats, 'trigger': request.get('trigger')})
        except Cancelled:  # stopped: no failed /compact (one that failed before still shows); an event of its own,
            emit({'event': 'cancelled'})  # so the harness, which knows why it stopped it, decides (out of time: failed)
            _quietly(store.log, 'compaction cancelled')
            _quietly(status, agent, lambda event: None)
            return 1
        except CompactionError as error:  # Uncovered among them: never handed to the harness's own compaction
            return fail(str(error))
        except Exception as error:  # report everything; the harness must never fall back silently
            import traceback
            store.log(f'compaction crashed:\n{traceback.format_exc()}')
            return fail(f'unexpected error: {error}')
        finally:
            _quietly(store.set_activity, None)
    for message in payload.get('messages', []):
        emit({'event': 'message', 'message': message})
    emit({'event': 'result', 'path': str(path), 'install_id': install_id, 'count': payload.get('count'), 'stats': stats})
    _quietly(store.log, f'compaction rendered {payload.get("count")} rows: {stats["tokens_before"]} -> '
                        f'{stats["tokens_after"]} estimated tokens over {stats["turns"]} turns')
    _outcome(store, attempt, False)  # unless a newer attempt started meanwhile (its outcome stands)
    try:
        status(agent, emit=lambda event: None)
    except Exception:  # the compaction is done; the status line is best effort
        pass
    return 0


def _quietly(write, *args):
    """A write of bookkeeping (activity, log, flags) that must never turn a compaction into a crash."""
    try:
        write(*args)
    except Exception:
        pass


def background(directory: str, marker: str | None = None, emit=None) -> int:
    """Note a turn end and start `settle` in its own session so it outlives the caller; never wait for it.

    `marker` is the harness's turn-end signal: where the finished turn ended (at
    a session's start, the start itself: every turn so far has ended). It is
    recorded while compaction is on. It never reads the conversation: the
    harness waits for this call at every turn end, and a large transcript can
    take seconds to read, and a full status holds the publishing lock while it
    does. The status printed here, for the harness, is the last one learned, with
    whether a builder runs; `settle`, in its own session, waits until the turn
    is stored, writes the status and its status-line item from the conversation,
    and builds. Background building off: `settle` only writes the status.
    """
    agent = _agent(directory)
    started = False
    if agent.settings.enabled and not agent.store.gone:
        store = agent.store
        if marker:
            store.mark_turn_end(marker)
        try:
            ensure(store.directory)
            log = (store.directory / 'build.log').open('a')
        except OSError:  # the agent went meanwhile, or its folder cannot be written: nothing to start for it
            status(agent, emit, marker=marker, cached=True)
            return 0
        with log:
            subprocess.Popen([sys.executable, '-m', 'multiverse.plugins', '-u', str(agent.root), 'run', 'compaction',
                              'settle', '--agent-dir', str(agent.directory), *(['--turn-ended', marker] if marker else [])],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True, close_fds=True)
        started = (agent.settings.builder.background and store.worker_holder() is None
                   and not support.short_of_rewrite(agent.root))  # below rewrite, settle builds nothing
    status(agent, emit, building=started, marker=marker, cached=True)
    return 0


def settle(directory: str, marker: str | None = None, sleep=time.sleep, clock=time.monotonic) -> int:
    """Wait until the harness has stored the turns `marker` ended (at most SETTLE_SECONDS), write the status,
    then run the builder when background building is on."""
    if _plugin_off(directory):  # turned off since the turn end started it: nothing to do, nothing to complain about
        return 0
    agent = _agent(directory)
    if agent.store.gone or not _on_now(agent):  # or the harness turned off
        return 0
    deadline = clock() + SETTLE_SECONDS
    while True:
        try:
            if not agent.source.storing(agent.source.turns(), marker or agent.store.turn_end()) or clock() >= deadline:
                break
        except (OSError, ValueError, KeyError):  # an unreadable transcript: status says so
            break
        sleep(SETTLE_POLL)
    short = support.short_of_rewrite(agent.root) if agent.settings.builder.background else None
    building = agent.settings.builder.background and not short and agent.store.worker_holder() is None
    if not status(agent, emit=lambda event: None, building=building, marker=marker, only_for=marker, patient=True):
        return 0  # a newer turn end's settle publishes, and builds, instead
    if not agent.settings.builder.background:
        return 0
    if short:  # nothing built now could be installed here: no tokens on trees, one note until the level changes
        _note_once(agent.store, short)
        return 0
    _note_once(agent.store, None)
    return worker(directory)


def _note_once(store, short):
    """Say in build.log, once, that the background builder waits for the rewrite level (`short`), and that it
    builds again (None) once it has it."""
    flag = store.directory / 'builder-waits.txt'
    try:
        if short and not flag.exists():
            store.log(f'the background builder waits: {short}')
            flag.write_text(short + '\n')
        elif not short and flag.exists():
            flag.unlink()
            store.log('the background builder builds again: compaction has the rewrite level here')
    except OSError:
        pass


def line(facts: dict, compact_failed: bool = False) -> str:
    """The status-line item: "trees 51/52 · building", failed turns and a failed compaction; '' while off or
    while the conversation cannot be read (no count to show)."""
    if not facts.get('enabled') or facts.get('turns') is None:
        return ''
    parts = [f"trees {facts.get('trees')}/{facts['turns']}"]
    if facts.get('building'):
        parts.append('building')
    if facts.get('failed'):
        parts.append(f"{facts['failed']} failed")
    if compact_failed:
        parts.append('/compact failed')
    return ' · '.join(parts)


def _cannot_run(directory, error, emit=None, compact_failed=None) -> int:
    """Compaction is on, but its settings can't run a compaction now (Unusable, not NotConverted): the status says
    so, with the reason, and the status-line item keeps the last counts learned with "/compact failed" once a
    compaction has (`compact_failed` None: as stored). It prints a status, so the harness's hook never takes it for
    the plugin being off (a helper that prints nothing), which would drop the item."""
    emit = emit or json_lines()
    store = Store(directory)
    facts = {'event': 'status', 'enabled': False}
    harness = _harness_of(directory)  # before the lock: the API's agent lookup can read session records and usage
    try:
        with store.item_lock():  # what it writes is learned under the lock, as show() does, and the switches read
            known = store.status()  # last: turned off meanwhile, the item stays as the off turn end left it ('')
            if harness is not None and _still_on(directory, harness):
                failed = bool(known.get('compact_failed')) if compact_failed is None else _failed_now(store, compact_failed, known)
                stored = known.get('counts') or {}
                facts = {'event': 'status', 'enabled': True, 'problem': str(error),
                         **{key: stored[key] for key in ('trees', 'turns', 'missing') if key in stored}}
                text = line(facts, failed) if stored.get('turns') is not None else ('/compact failed' if failed else '')
            else:
                text = ''
            if not store.gone:
                support.MV.statusline.write(Path(directory), 'compaction', text)
    except Exception:  # the status line is best effort; the status printed still says why
        if not facts['enabled']:
            facts = {'event': 'status', 'enabled': True, 'problem': str(error)}
    emit(facts)
    return 0


def _harness_of(directory) -> str | None:
    """The agent's harness name, for _still_on, or None when it can't be had (the plugin off there included). Asked
    before the item lock: the API's agent lookup lists the agent with its session and usage, which can read
    transcripts, and an off turn end must never wait behind that."""
    directory = Path(directory).resolve()
    try:
        return support.MV.universe(directory.parents[2]).agent(directory.name).harness
    except Exception:
        return None


def _still_on(directory, harness) -> bool:
    """For _cannot_run, under the item lock: whether tree compaction is still on for the agent, read afresh, and
    only from the two switches (cheap reads, never a transcript). Off when the plugin is off in its universe (no
    access level) or the harness is off in the settings; settings that still cannot be read count as on, since that
    is the failure shown. Anything it cannot tell counts as off: an empty item costs nothing the next status does
    not write again."""
    directory = Path(directory).resolve()
    try:
        root = directory.parents[2]
        if support.MV.access(root) is None:
            return False
    except Exception:
        return False
    try:
        return settings_file.load(root).for_harness(harness).enabled
    except settings_file.NotConverted:
        return False
    except ValueError:
        return True


def show(agent, facts: dict, compact_failed: bool | None = None, stored_counts: bool = False):
    """Write the agent's `compaction` status-line item (state/agents/<id>/status-items/compaction.txt).
    `compact_failed` None: as the status file says. `stored_counts`: with the counts stored now, read under the
    item lock as the flag is (a status stores its counts before it writes the item), so a refresh that didn't
    learn them never writes older counts over a newer item, and the last writer has the newest flag."""
    if agent.store.gone:  # never recreate the folder of an agent that is gone
        return
    with agent.store.item_lock():
        if stored_counts:
            try:
                stored = agent.store.status().get('counts') or {}
            except (OSError, ValueError):
                stored = {}
            facts = {**facts, **{key: stored[key] for key in ('trees', 'turns', 'missing') if key in stored}}
        if facts.get('enabled') and not _on_now(agent):
            # Turned off since this status was learned: write what the turn end writes while off (nothing), or an
            # older status read while it was on would put back an item the off turn end cleared.
            facts = {**facts, 'enabled': False}
        compact_failed = _failed_now(agent.store, compact_failed)  # an Unstored failure, against the status now
        if compact_failed is None:
            compact_failed = agent.store.status().get('compact_failed', False)
            if not compact_failed and not _writable(agent.store.directory):
                # The flag of a failed /compact could not be stored there: keep what the item already says.
                compact_failed = '/compact failed' in _item(agent)
        try:
            support.MV.statusline.write(agent.directory, 'compaction', line(facts, compact_failed))
        except (OSError, ValueError):  # the status line is best effort
            pass


def _on_now(agent) -> bool:
    """Whether tree compaction is on for the agent now (either may have changed since the agent was opened): the
    plugin on in its universe (the API's access level, which reads plugins.json afresh: None where it is off) and
    its harness on in the settings. Settings it cannot use, or not converted yet, act as off; so does an access
    level that cannot be read, since clearing the item costs nothing a later status does not write again."""
    try:
        return (support.MV.access(agent.root) is not None
                and settings_file.load(agent.root).for_harness(agent.harness).enabled)
    except (OSError, ValueError):
        return False


def _writable(directory) -> bool:
    """Whether the agent's compaction folder takes writes (it is missing, which a write makes, or writable)."""
    return not os.path.isdir(directory) or os.access(directory, os.W_OK | os.X_OK)


def _item(agent) -> str:
    """The agent's status-line item as last written ('' when there is none)."""
    try:
        return (Path(agent.directory) / 'status-items' / 'compaction.txt').read_text()
    except (OSError, ValueError):
        return ''


def status(agent, emit=None, building=False, marker=None, only_for=None, compact_failed=None, cached=False,
           patient=False) -> int:
    """One JSON line on where the agent's compaction stands, written to its status-line item too.

    With compaction on: `trees`, `turns` and `missing` as counts() says ("trees
    N/M" means the same everywhere), whether a builder runs, and how many turns'
    builds failed. Off, or when the conversation cannot be read (`problem`),
    there are no counts.

    It is learned and written under the agent's publishing lock. `only_for`, a
    turn-end marker: write only while it is still the newest recorded (a
    turn end's `settle` that finishes after a newer one's never puts back its
    older count); returns False, writing nothing, when it is not.
    `compact_failed`: None, or an Unstored failure (a failed install whose flag
    could not be stored). What the item shows is decided as it is written, under
    the item lock, from the newest stored attempt's outcome: never a flag a
    caller captured earlier, so an attempt that isn't the newest never paints. When
    the agent's compaction folder cannot be written, the status is still learned
    and shown, without the publishing lock. `cached`, for the turn-end call, which
    a harness waits for under a time limit: the counts the last full status stored,
    without reading the conversation, and without the publishing lock, which a full
    status holds while it reads; so it writes no status-line item, except to clear
    it while compaction is off (that needs no counts). The turn end's `settle`
    writes the item from the conversation once the turn is stored. `patient`: wait
    out a moment's refusal to read the conversation (settle, the worker); else it
    reads once (a refresh someone waits on), and a conversation that can't be read
    keeps the last counts learned on the status line, with the `problem`.
    """
    emit = emit or json_lines()
    store = agent.store
    publishing, contended = None, False
    if not cached and not patient:  # never wait for a status that is waiting out a busy transcript
        try:
            publishing = store.publishing(wait=False)
            if not publishing.__enter__():
                publishing, cached, contended = None, True, True  # the last counts learned, below
        except AgentGone:
            raise
        except OSError:  # its folder cannot be written: show what is known anyway, as below
            publishing = None
    if cached:
        facts = {'event': 'status', 'enabled': agent.settings.enabled,
                 'building': building or store.worker_holder() is not None,
                 'failed': len(store.status().get('failures', {}))}
        if agent.settings.enabled:
            stored = store.status().get('counts') or {}
            facts.update({key: stored[key] for key in ('trees', 'turns', 'missing') if key in stored})
            if contended:  # a refresh, perhaps of a failed /compact: the item with the counts and flag stored now,
                show(agent, facts, compact_failed, stored_counts=True)  # whichever of it and the holder writes last
        else:
            show(agent, facts, compact_failed)  # off: '' clears an item left from while it was on
        emit(facts)
        return True
    if publishing is None and patient:
        try:
            publishing = store.publishing()
            publishing.__enter__()
        except AgentGone:
            raise
        except OSError:  # its folder cannot be written (EACCES, a full disk): show what is known anyway
            publishing = None
    try:
        if only_for is not None and store.turn_end() not in (None, only_for):
            return False
        facts = {'event': 'status', 'enabled': agent.settings.enabled,
                 'building': building or store.worker_holder() is not None,
                 'failed': len(store.status().get('failures', {}))}
        if agent.settings.enabled:
            try:
                facts.update(counts(agent, marker, patient))
                learned = True
            except (OSError, ValueError, KeyError) as error:
                facts['problem'], learned = str(error), False
                try:  # the last counts learned, as the turn-end call shows: never an empty item for a busy moment
                    stored = store.status().get('counts') or {}
                    facts.update({key: stored[key] for key in ('trees', 'turns', 'missing') if key in stored})
                except (OSError, ValueError):
                    pass
        if 'turns' in facts and learned:  # stored before the item is written: see show(stored_counts)
            try:
                store.set_counts({key: facts[key] for key in ('trees', 'turns', 'missing')})
            except (OSError, ValueError):  # what the settings screen shows; best effort
                pass
        show(agent, facts, compact_failed)
    finally:
        if publishing is not None:
            publishing.__exit__(None, None, None)
    emit(facts)
    return True


def counts(agent, marker=None, patient=False) -> dict:
    """What "trees N/M" means everywhere (status line, mv2 compaction, the settings screen): `turns` the completed
    turns (ended by `marker`, else the last recorded turn end, and stored in full; a turn in progress never counts),
    `trees` those of them with their tree (a turn of one leaf is its own tree, one with none needs none), and
    `missing` the trees a compaction now would still build."""
    store = agent.store
    schedule, _ = agent.schedule()
    turns = conversation(agent.source.turns(patient=patient))
    rows = plan(turns, schedule, store, ended_count(agent.source, turns, marker or store.turn_end()))
    ended = {turn.id for turn in agent.source.completed(turns, marker or store.turn_end())}
    completed = [row for row in rows if row['turn'] in ended]
    return {'trees': sum(1 for row in completed if row['has_tree'] or not row['leaves']), 'turns': len(completed),
            'missing': sum(1 for row in rows if row['needs_tree'] and not row['has_tree'])}


@contextmanager
def _signals(handler):
    """SIGTERM, SIGINT and SIGHUP go to `handler` while the block runs, and back to what they were after it."""
    previous = {signum: signal.signal(signum, handler) for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    try:
        yield
    finally:
        for signum, old in previous.items():
            signal.signal(signum, old)


def worker(directory: str) -> int:
    if _plugin_off(directory):  # turned off since it was started: nothing to build, nothing to complain about
        return 0
    agent = _agent(directory)
    store = agent.store
    if not _on_now(agent):  # or the harness turned off
        return 0
    try:
        held = store.worker_lock()
    except AgentGone:
        return 0
    if held is None:
        return 0
    cancel = threading.Event()

    def stop(signum, frame):
        cancel.set()
        agent.source.cancel()

    with _signals(stop), held:
        reporter = Reporter(store)
        # A turn may end while we build: look again, trees and span summaries alike, until a round builds nothing
        # and no turn ended during it (its own background start found this builder running and left it the turn).
        recent = lambda item: store.recent_failure(item.id, BACKGROUND_RETRY_AFTER) is not None
        built = 0
        for _ in range(5):
            marker = store.turn_end()
            try:  # the read waits out a busy transcript, and a cancel stops it as it stops a build
                every = agent.source.turns()
                turns = conversation(agent.source.completed(every, marker))  # trees: only turns stored in full
                build = Build(agent.source, store, agent.settings.builder, reporter, cancel)
                build.place(turns)
                summaries = levels.Summaries(build)
                build.turns(turns, wait=False, skip=recent)
                # Then the span summaries that have become usable (levels.py), oldest first, over the turns and
                # count a compaction uses (ended_count), or the two would reject each other's. One that fails is
                # recorded and left until BACKGROUND_RETRY_AFTER has passed, as a turn is; /compact builds it then.
                summaries.ensure(conversation(every), levels.layout(ended_count(agent.source, every, marker), store.frame()),
                                 wait=False, skip=recent)
            except Cancelled:
                return 0
            except levels.SummaryFailed:
                pass  # recorded (Summaries.ensure) unless it was no failure of its own; left for a later round
            built += build.built + summaries.built
            if build.built == 0 and summaries.built == 0 and store.turn_end() == marker:
                break
    # Done: say so on the status line now, once the worker lock is released (its holder reads as "building"),
    # rather than at the harness's next status refresh.
    if built:
        try:
            status(agent, emit=lambda event: None, patient=True)
        except (OSError, ValueError, KeyError, CompactionError):  # the status line is best effort
            pass
    return 0


def guard(stdin_text: str) -> int:
    """Claude-style PreCompact hook: allow a subagent's own compaction; refuse the session's while tree
    compaction is on for it, whatever install made of it (a failed one included, and settings it can't run a
    compaction with now), and allow it once compaction is off there (the harness or the universe's settings turned
    it off, or a compaction.json is not converted yet), as the session.compact hook then does."""
    try:
        event = json.loads(stdin_text or '{}')
    except ValueError:
        event = {}
    if isinstance(event, dict) and event.get('agent_id'):
        return 0
    where = os.environ.get('MV2_AGENT_DIR')
    root = Path(where).resolve().parents[2] if where and len(Path(where).resolve().parents) > 2 else None
    if root is not None and settings_file.not_converted(root):
        print(f"mv2 compaction: {settings_file.NOT_CONVERTED}; the harness's own compaction runs until then.",
              file=sys.stderr)
        return 0
    if where:
        try:
            agent = _agent(where)
            off, reason = not agent.settings.enabled, off_reason(agent.harness)
        except settings_file.NotConverted as error:
            off, reason = True, str(error)
        except settings_file.Unusable as error:  # on, but its settings can't run a compaction now: refuse, with why
            print(f"mv2 compaction: {error}; the harness's own compaction does not run in its place.", file=sys.stderr)
            return 2
        except (OSError, ValueError, KeyError, CompactionError):  # on, but the session cannot be read: refuse
            off, reason = False, ''
        if off:
            print(f"mv2 compaction: {reason}; the harness's own compaction runs.", file=sys.stderr)
            return 0
    log = f' See {Path(where) / "compaction" / "build.log"}.' if where else ''
    print('mv2 compaction is enabled for this session, but it did not install a compaction, so the '
          f"harness's own compaction was blocked.{log}", file=sys.stderr)
    return 2


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m multiverse.plugins run compaction', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=ACTIONS)
    parser.add_argument('--agent-dir', default=os.environ.get('MV2_AGENT_DIR'))
    parser.add_argument('--turn-ended', help="background, settle, status: the harness's marker for where the finished "
                                             'turn ended')
    parser.add_argument('--compacted', nargs='?', type=int, const=-1, default=None, metavar='ATTEMPT',
                        help="status: the harness's own compaction of ATTEMPT just succeeded, so no /compact has failed "
                             'since, unless a newer attempt has started')
    parser.add_argument('--compact-failed', type=int, metavar='ATTEMPT',
                        help='status: the harness saw its compaction attempt ATTEMPT fail (its hook ran out of time, '
                             'its helper stopped), which the helper may not have recorded; ignored once a newer '
                             'attempt has started')
    args = parser.parse_args(argv)
    if args.action == 'guard':
        return guard(sys.stdin.read())
    if not args.agent_dir:
        parser.error('--agent-dir is required outside an agent session')
    if args.action == 'install':
        emit = json_lines()
        try:
            request = json.loads(sys.stdin.read() or '{}')
            if not isinstance(request, dict):
                raise ValueError('the request must be an object')
        except ValueError as error:
            emit({'event': 'failed', 'message': f'unreadable install request: {error}'})
            return 1
        return install(args.agent_dir, request, emit)
    try:
        if args.action == 'background':
            return background(args.agent_dir, args.turn_ended)
        if args.action == 'status':
            agent = _agent(args.agent_dir)
            if args.compacted is not None:  # the harness's own compaction of ATTEMPT just succeeded (tree
                # compaction is off for it): cleared unless a newer attempt has started (bare: as before)
                _outcome(agent.store, None if args.compacted == -1 else args.compacted, False)
            shown = None  # what the item shows is read under its lock, never captured
            if args.compact_failed is not None:  # a failure only the harness saw, unless a newer attempt started;
                outcome = _outcome(agent.store, args.compact_failed, True)  # one that can't be stored still shows
                shown = _shown_failed(agent.store, args.compact_failed, outcome)
            status(agent, marker=args.turn_ended, compact_failed=shown)
            return 0
        if args.action == 'settle':
            return settle(args.agent_dir, args.turn_ended)
        return worker(args.agent_dir)
    except settings_file.NotConverted as error:
        # Nothing to build or show until the settings are converted; the status line drops the item.
        json_lines()({'event': 'status', 'enabled': False, 'problem': str(error)})
        try:
            support.MV.statusline.write(Path(args.agent_dir), 'compaction', '')
        except Exception:  # the status line is best effort
            pass
        return 0
    except settings_file.Unusable as error:  # on, but its settings can't run a compaction now
        if args.action in ('background', 'status'):
            return _cannot_run(args.agent_dir, error)
        print(f'mv2 compaction {args.action}: {error}', file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, CompactionError) as error:
        print(f'mv2 compaction {args.action}: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
