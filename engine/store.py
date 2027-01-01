"""The agent's compaction directory: trees, locks, log, status and installs.

    state/agents/<id>/compaction/
      config.json              the agent's own scheduler (config.py)
      trees/<turn>.json        one summary tree per turn, leaves by reference
      trees/<turn>.lock        held while a process builds that turn
      worker.lock, install.lock  the background builder and a running compaction
      turn-end.json            where the newest finished turn ended (the harness's marker)
      build.log                every build event, errors and retries included
      status.json              current activity, recent errors, failed turns, the last tree counts
      installs/<id>.json       what a compaction rendered, for its install record
      installed.jsonl          the rows each install added, as the harness recorded them
"""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
from uuid import uuid4

from multiverse.plugins import api
from multiverse.plugins.api import files
from .model import Turn, tree_from_record, tree_record

now, read = files.now, files.read_json


class AgentGone(OSError):
    """The agent's folder is gone (removed, moved to the trash): nothing more is written for it. An OSError, so
    every caller that already treats a file it cannot write as "not here" does so for this too. mv2's own
    api.AgentGone (API 1.10) arrives as this."""


class Unwritable(OSError):
    """A file or folder of the agent's compaction state that cannot be written (EACCES, a full disk). mv2's API
    raises api.Error for these, which is not an OSError; every caller here treats them as one."""


def write(path, value):
    """files.write_json: atomic, and never makes a gone agent's folder again (API 1.10)."""
    try:
        return files.write_json(path, value)
    except api.AgentGone as error:
        raise AgentGone(str(error)) from error
    except api.Error as error:
        raise Unwritable(str(error)) from error


def ensure(path):
    """files.ensure_dir: the directory and its missing parents, never a gone agent's folder (API 1.10)."""
    try:
        return files.ensure_dir(path)
    except api.AgentGone as error:
        raise AgentGone(str(error)) from error
    except api.Error as error:
        raise Unwritable(str(error)) from error


@contextmanager
def lock(path):
    """files.lock, the exclusive waiting lock; AgentGone for a gone agent's folder, Unwritable for one that
    cannot be written."""
    try:
        held = files.lock(path)
        held.__enter__()
    except api.AgentGone as error:
        raise AgentGone(str(error)) from error
    except api.Error as error:
        raise Unwritable(str(error)) from error
    try:
        yield
    finally:
        held.__exit__(None, None, None)

RECENT_ERRORS = 20


def _filename(name: str) -> str:
    if re.fullmatch(r'[A-Za-z0-9_-]{1,80}', name):
        return name
    return 'turn-' + hashlib.sha256(name.encode()).hexdigest()[:32]


def _alive(holder: dict) -> bool:
    """Whether the process that wrote a lock still runs it.

    A bare PID check is not enough: an old lock outlives a killed builder and its
    PID can be reused, so the process must also still be a Multiverse one.
    """
    try:
        pid = int(holder['pid'])
    except (KeyError, TypeError, ValueError):
        return False
    if holder.get('host') != socket.gethostname():
        return True  # cannot check another host's process; assume it is working
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        command = subprocess.run(['ps', '-p', str(pid), '-o', 'command='], stdin=subprocess.DEVNULL, capture_output=True,
                                 text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return True  # cannot tell: a false "alive" only delays; a false "dead" would race
    return 'multiverse' in command


class Held:
    """A lock file this process created; `release()` removes it if still ours."""

    def __init__(self, path: Path, token: str):
        self.path, self.token = path, token

    def release(self):
        try:
            if json.loads(self.path.read_text()).get('token') == self.token:
                self.path.unlink()
        except (OSError, ValueError):
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()



class Store:
    """One agent's compaction directory. It writes only while the agent still exists (its folder holds
    properties.json): a builder or helper that outlives its agent never recreates the folder, which mv2 would
    read as a damaged agent. Bookkeeping (log, status, turn end) is then skipped; work (locks, trees, installs)
    raises AgentGone so whoever does it stops."""

    def __init__(self, agent_dir):
        self.agent_dir = Path(agent_dir)
        self.directory = self.agent_dir / 'compaction'
        self.trees = self.directory / 'trees'
        self.summaries = self.directory / 'summaries'

    @property
    def gone(self) -> bool:
        return not (self.agent_dir / 'properties.json').is_file()

    def _writable(self):
        if self.gone:
            raise AgentGone(f'{self.agent_dir.name} is no longer an agent here (its folder is gone)')

    # Locks -----------------------------------------------------------------

    def _acquire(self, path: Path, purpose: str) -> Held | None:
        """Create the lock file, clearing one left by a process that is gone; None if held."""
        self._writable()
        ensure(path.parent)
        token = str(uuid4())
        holder = {'pid': os.getpid(), 'host': socket.gethostname(), 'token': token, 'purpose': purpose, 'at': now()}
        for _ in range(2):
            try:
                descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            except FileExistsError:
                if self._holder(path) is not None:
                    return None
                continue  # a stale lock was just removed
            with os.fdopen(descriptor, 'w') as handle:
                json.dump(holder, handle)
            return Held(path, token)
        return None

    def _holder(self, path: Path) -> dict | None:
        """Who holds a lock; removes it and returns None when its process is gone."""
        try:
            holder = json.loads(path.read_text())
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            # Written but not yet flushed by its creator, or torn by a crash: trust a fresh one.
            try:
                if time.time() - path.stat().st_mtime < 10:
                    return {'pid': None, 'purpose': 'starting'}
                path.unlink()
            except OSError:
                pass
            return None
        if _alive(holder):
            return holder
        try:
            path.unlink()
        except OSError:
            pass
        return None

    def turn_lock(self, turn_id: str, purpose: str) -> Held | None:
        return self._acquire(self.trees / f'{_filename(turn_id)}.lock', purpose)

    def turn_holder(self, turn_id: str) -> dict | None:
        return self._holder(self.trees / f'{_filename(turn_id)}.lock')

    def worker_lock(self) -> Held | None:
        return self._acquire(self.directory / 'worker.lock', 'background')

    def worker_holder(self) -> dict | None:
        return self._holder(self.directory / 'worker.lock')

    def install_lock(self) -> Held | None:
        return self._acquire(self.directory / 'install.lock', 'install')

    def install_holder(self) -> dict | None:
        return self._holder(self.directory / 'install.lock')

    def regroup_lock(self) -> Held | None:
        """Held while the summaries built under an earlier grouping of the turns are carried over (regroup.py)."""
        return self._acquire(self.directory / 'regroup.lock', 'regroup')

    # Trees -----------------------------------------------------------------

    def tree_path(self, turn_id: str) -> Path:
        return self.trees / f'{_filename(turn_id)}.json'

    def load_tree(self, turn: Turn) -> bool:
        """Attach the turn's cached tree; False when there is none that fits."""
        if len(turn.leaves) <= 1:
            turn.root = turn.leaves[0] if turn.leaves else None
            return bool(turn.leaves)
        try:
            record = read(self.tree_path(turn.id))
        except (OSError, ValueError):
            return False
        root = tree_from_record(turn, record)
        if root is None:
            return False
        turn.root = root
        return True

    def save_tree(self, turn: Turn, root, **meta):
        self._writable()
        write(self.tree_path(turn.id), tree_record(turn, root, built_at=now(), **meta))
        turn.root = root

    # Span summaries (levels.py) -----------------------------------------

    def summary_lock(self, key: str, purpose: str) -> Held | None:
        return self._acquire(self.summaries / f'{_filename(key)}.lock', purpose)

    def frame(self):
        """The summaries kept from an earlier grouping of the turns (regroup.py), as a levels.Frame: empty when none."""
        from .levels import Frame, Span
        try:
            value = read(self.directory / 'regroup.json')
            def span(item):
                return Span(item['level'], item['start'], item['length'], tuple(span(part) for part in item.get('parts', ())))
            return Frame(value['origin'], tuple(span(item) for item in value['kept']))
        except (OSError, ValueError, KeyError, TypeError):
            return Frame()

    def load_summary(self, key: str, inputs: str) -> dict | None:
        """The stored summary of span `key`, or None when there is none, it is damaged, or it was built from other
        inputs (levels.Cache: its turns as they read then, and the earlier summaries it saw)."""
        try:
            record = read(self.summaries / f'{_filename(key)}.json')
        except (OSError, ValueError):
            return None
        if (not isinstance(record, dict) or record.get('schema') != 1 or record.get('inputs') != inputs
                or not isinstance(record.get('text'), str) or not record['text'].strip()):
            return None
        return record

    def save_summary(self, key: str, record: dict):
        self._writable()
        ensure(self.summaries)
        write(self.summaries / f'{_filename(key)}.json', {'schema': 1, 'key': key, **record, 'built_at': now()})

    def rekey(self, moves: dict):
        """Give trees and failures the IDs a harness's turns have now ({former ID: ID}), once. A tree is moved only
        while it holds both IDs' locks, so no builder of either is active, and never over one already built under
        the new ID: the check and the move happen under both, or a builder of the new ID could publish between
        them and lose its tree to the stale one."""
        if self.gone:
            return
        for former, turn_id in moves.items():
            source, target = self.tree_path(former), self.tree_path(turn_id)
            if not source.exists():
                continue
            old = self.turn_lock(former, f'giving its tree the ID {turn_id}')
            if old is None:  # an older builder is writing it under its former ID: the next read moves it
                continue
            with old:
                new = self.turn_lock(turn_id, f'taking the tree built as {former}')
                if new is None:  # a builder is building it under its new ID: its tree stands, the next read drops this
                    continue
                with new:
                    if target.exists():
                        source.unlink(missing_ok=True)
                    else:
                        os.replace(source, target)
        failures = self.status().get('failures') or {}
        if any(former in failures for former in moves):
            with self._status() as status:
                kept = status.setdefault('failures', {})
                for former, turn_id in moves.items():
                    if former in kept:
                        moved = kept.pop(former)
                        kept.setdefault(turn_id, moved)

    def tree_count(self) -> int:
        return len(list(self.trees.glob('*.json'))) if self.trees.is_dir() else 0

    # Log and status --------------------------------------------------------

    def log(self, message: str):
        if self.gone:
            return
        line = f'{now()} [{os.getpid()}] {message}\n'
        try:
            ensure(self.directory)
            with (self.directory / 'build.log').open('a') as handle:
                handle.write(line)
        except (AgentGone, FileNotFoundError):  # gone meanwhile: nothing to log for it
            return

    @contextmanager
    def _status(self):
        if self.gone:  # nothing to keep for an agent that is gone
            yield {}
            return
        path = self.directory / 'status.json'
        try:
            held = lock(self.directory / '.status.lock')
            held.__enter__()
        except AgentGone:  # gone meanwhile
            yield {}
            return
        try:
            try:
                status = read(path)
            except (OSError, ValueError):
                status = {}
            yield status
            try:
                write(path, status)
            except AgentGone:
                pass
        finally:
            held.__exit__(None, None, None)

    def status(self) -> dict:
        try:
            return read(self.directory / 'status.json')
        except (OSError, ValueError):
            return {}

    def set_activity(self, activity: dict | None):
        with self._status() as status:
            status['activity'] = {**activity, 'pid': os.getpid(), 'at': now()} if activity else None

    def add_error(self, entry: dict):
        with self._status() as status:
            status['errors'] = [*status.get('errors', []), {**entry, 'at': now()}][-RECENT_ERRORS:]

    @contextmanager
    def publishing(self, wait=True):
        """Held while the status is learned and written (status line item, counts), so writers never interleave.
        Yields True once held; with `wait` False it yields False at once while another status holds it (one
        waiting out a busy transcript can hold it for a minute), for a refresh that someone waits on."""
        if self.gone:
            yield True
            return
        try:
            ensure(self.directory)
            if wait:
                held = lock(self.directory / '.publish.lock')
                held.__enter__()
            else:  # the same flock files.lock takes, tried without waiting (the API's lock always waits)
                held = (self.directory / '.publish.lock').open('a')
                try:
                    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    held.close()
                    yield False
                    return
        except AgentGone:  # gone meanwhile: what is written skips itself
            yield True
            return
        try:
            yield True
        finally:
            if wait:
                held.__exit__(None, None, None)
            else:
                fcntl.flock(held, fcntl.LOCK_UN)
                held.close()

    @contextmanager
    def item_lock(self):
        """Held only while the status-line item is checked and written, never while a status is learned: so an
        item written for compaction off and one learned while it was on are never interleaved, and the turn end,
        which clears it while off, never waits on a transcript read (publishing() covers those). Best effort: a
        folder that is gone or cannot be written takes no lock."""
        try:
            ensure(self.directory)
            held = lock(self.directory / '.item.lock')
            held.__enter__()
        except OSError:  # AgentGone and Unwritable among them
            yield
            return
        try:
            yield
        finally:
            held.__exit__(None, None, None)

    def set_counts(self, counts: dict):
        """The last "trees N/M" status learned (actions.counts), for screens that must not read transcripts."""
        with self._status() as status:
            status['counts'] = {**counts, 'at': now()}

    def set_compact_failed(self, failed: bool):
        """Whether the session's last compaction failed (the status line says so until one succeeds)."""
        with self._status() as status:
            status['compact_failed'] = bool(failed)

    def note_attempt(self, attempt):
        """The newest compaction attempt the harness has started (its own increasing number), so a failure it reports
        later for an older attempt never overwrites a newer outcome (mark_failed)."""
        if not isinstance(attempt, int) or isinstance(attempt, bool):
            return
        with self._status() as status:
            latest = status.get('attempt')
            if not isinstance(latest, int) or attempt > latest:
                status['attempt'] = attempt

    def mark_failed(self, attempt: int) -> bool:
        """A failure the harness saw for `attempt` (its hook ran out of time, its helper stopped): "/compact failed"
        unless a newer attempt has started since (its outcome stands); False when it was older."""
        with self._status() as status:
            latest = status.get('attempt')
            if isinstance(latest, int) and attempt < latest:
                return False
            status['attempt'] = attempt
            status['compact_failed'] = True
            return True

    def clear_failed(self, attempt: int) -> bool:
        """A compaction attempt that worked: no "/compact failed", unless a newer attempt has started since (its
        outcome stands, failed or not); False when it was older."""
        with self._status() as status:
            latest = status.get('attempt')
            if isinstance(latest, int) and attempt < latest:
                return False
            status['attempt'] = attempt
            status['compact_failed'] = False
            return True

    def set_failure(self, turn_id: str, reason: str | None):
        with self._status() as status:
            failures = status.setdefault('failures', {})
            if reason is None:
                failures.pop(turn_id, None)
            else:
                previous = failures.get(turn_id, {})
                failures[turn_id] = {'reason': reason, 'at': now(), 'count': previous.get('count', 0) + 1,
                                     'epoch': time.time()}

    def recent_failure(self, turn_id: str, within: float) -> dict | None:
        failure = self.status().get('failures', {}).get(turn_id)
        return failure if failure and time.time() - failure.get('epoch', 0) < within else None

    # Turn ends -------------------------------------------------------------

    def mark_turn_end(self, marker: str):
        """Remember the harness's marker for the newest finished turn."""
        if self.gone:
            return
        try:
            write(self.directory / 'turn-end.json', {'marker': marker, 'at': now()})
        except OSError:  # gone meanwhile, or its folder cannot be written: nothing to remember it in
            return

    def turn_end(self) -> str | None:
        try:
            marker = read(self.directory / 'turn-end.json').get('marker')
        except (OSError, ValueError, AttributeError):
            return None
        return marker if isinstance(marker, str) and marker else None

    # Installs --------------------------------------------------------------

    def save_install(self, payload: dict) -> tuple[str, Path]:
        self._writable()
        install_id = str(uuid4())
        path = self.directory / 'installs' / f'{install_id}.json'
        write(path, {**payload, 'install_id': install_id, 'created_at': now()})
        return install_id, path

    def save_offer(self, request_id: str, payload: dict) -> Path:
        """What GOAT answered mv2's history request `request_id` with (engine/history.py), in offers/. Only mv2 knows
        whether it was installed, so nothing here counts an offer as an install."""
        self._writable()
        if not re.fullmatch(r'[A-Za-z0-9._-]{1,120}', request_id or ''):
            raise ValueError('Invalid request ID')
        path = self.directory / 'offers' / f'{request_id}.json'
        write(path, {**payload, 'request': request_id, 'created_at': now()})
        return path

    def load_install(self, install_id: str) -> dict:
        if not re.fullmatch(r'[0-9a-f-]{36}', install_id):
            raise ValueError('Invalid install ID')
        return read(self.directory / 'installs' / f'{install_id}.json')

    def add_installed(self, record: dict):
        self._writable()
        ensure(self.directory)
        with lock(self.directory / '.installed.lock'):
            with (self.directory / 'installed.jsonl').open('a') as handle:
                handle.write(json.dumps({**record, 'at': now()}, ensure_ascii=False) + '\n')
                handle.flush()
                os.fsync(handle.fileno())

    def installed(self) -> list[dict]:
        path = self.directory / 'installed.jsonl'
        records = []
        try:
            for line in path.read_text().splitlines():
                try:
                    records.append(json.loads(line))
                except ValueError:
                    continue  # a torn last line from a crash
        except FileNotFoundError:
            pass
        return records
