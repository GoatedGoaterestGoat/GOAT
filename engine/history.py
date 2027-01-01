"""GOAT's answer when mv2 asks for the history an agent's model sees from now on (plugin API 1.30).

mv2 asks while the agent is idle (a harness that installs a replacement while it holds the agent's input, Codex's
checkpoint): history.replace(family, answer) for each harness family whose source reads mv2's normalized transcript
(support.ANSWERED). The answer is the agent's conversation compacted as a /compact compacts it, as normalized entries,
read at the request's tip and generation; mv2 checks it against the transcript again and installs it.

Nothing here ever falls back: every failure is a Decline with its reason, and the agent's history stays as it was
(the harness's own compaction never runs in its place while tree compaction is on). The answer may build what is
missing first (the tree of the turn that just ended, a span summary), by at most the request's deadline: at the
deadline, or when mv2 sets request.cancel, every model run still going stops, no run or retry starts after it, and
the answer declines without recording anything. What it answered is kept in offers/, never counted as an
install: only mv2 knows whether it was installed.
"""
import threading
import time
import traceback

from multiverse.plugins import api

from .. import support
from .build import Cancelled, Reporter
from .config import Unusable
from .pipeline import CompactionError, compact
from .store import AgentGone


def _late(request) -> bool:
    cancelled = request.cancel is not None and request.cancel.is_set()
    return cancelled or time.monotonic() >= request.deadline


def answer(request):
    """The compacted conversation of request.agent as an api.Replacement, or an api.Decline saying why not."""
    if _late(request):
        return api.Decline('the request had expired before GOAT could answer it', retry=True)
    try:
        agent = support.open_request(request)
    except support.NoSource as error:
        return api.Decline(str(error))
    except Unusable as error:
        return api.Decline(f'{error}; fix it, or turn tree compaction off for this harness')
    except (OSError, ValueError, CompactionError) as error:
        return api.Decline(str(error))
    if not agent.settings.enabled:
        return api.Decline(f'tree compaction is off for the {agent.harness} harness')
    short = support.short_of_rewrite(agent.root)
    if short:  # mv2's dispatcher asks for rewrite first; this is the second guard
        return api.Decline(short)
    available = request.budget.available if request.budget is not None else None
    if available is not None and available <= 0:
        return api.Decline(f'the {agent.harness} harness leaves no room for a compacted conversation')
    try:
        schedule, _ = agent.schedule()
    except ValueError as error:
        return api.Decline(str(error))
    # The settings' budget, no more than the room the harness leaves. What the settings keep whole stays whole
    # (last_k_raw's newest turns, whatever the budget): an answer that then doesn't fit is declined, saying so.
    changes = {'budget': available} if available is not None and schedule.budget > available else None
    store = agent.store
    try:
        held = store.install_lock()
    except (AgentGone, OSError) as error:
        return api.Decline(str(error))
    if held is None:
        return api.Decline('another compaction of this session is already running', retry=True)
    stop = threading.Event()  # the build's own cancel: set at the deadline or when mv2 stops waiting

    def watch():
        while not stop.is_set():
            if _late(request):
                stop.set()
                agent.source.cancel()  # every run still going stops; none starts after
                return
            stop.wait(0.05)
    watcher = threading.Thread(target=watch, name='goat-history-deadline', daemon=True)
    with held:
        watcher.start()
        try:
            payload, stats = compact(agent, None, Reporter(store), stop, changes)
        except Cancelled:
            return _expired(store, request)
        except CompactionError as error:
            if stop.is_set():
                return _expired(store, request)
            store.log(f'compaction for request {request.id} declined: {error}')
            return api.Decline(str(error))
        except Exception as error:  # report everything; never a silent fallback
            store.log(f'compaction for request {request.id} crashed:\n{traceback.format_exc()}')
            return api.Decline(f'unexpected error: {error}')
        finally:
            done = stop.is_set()
            stop.set()
            watcher.join()
        if done:
            return _expired(store, request)
        entries = tuple(api.normalized.entry_from_data(data) for data in payload['entries'])
        refused = sorted({entry.kind for entry in entries} - set(request.kinds or ()))
        if refused:
            return api.Decline(f"the {agent.harness} harness can't take {', '.join(refused)} entries")
        if not entries:
            return api.Decline('there is no conversation to compact yet', retry=True)
        if available is not None and stats['tokens_after'] > available:
            remedy = ''
            if schedule.scheduler == 'last_k_raw' and schedule.k:
                remedy = (f'; last_k_raw keeps the newest {schedule.k} turn(s) whole whatever the budget: lower k '
                          f'for this harness (harnesses.{agent.harness}.default) to fit')
            return api.Decline(f'the compacted conversation needs about {stats["tokens_after"]} tokens, more than the '
                               f'{available} the {agent.harness} harness leaves for it{remedy}')
        if _late(request):  # the last moment before anything is written: a late answer leaves nothing behind
            return _expired(store, request)
        # Only mv2 knows whether it is installed: what GOAT offered is kept apart and never counted as an install.
        store.save_offer(request.id, {**payload, 'stats': stats, 'trigger': request.reason})
        store.log(f'compaction for request {request.id}: {len(entries)} entries, {stats["tokens_before"]} -> '
                  f'{stats["tokens_after"]} estimated tokens over {stats["turns"]} turns')
        return api.Replacement(entries)


def _expired(store, request):
    store.log(f'compaction for request {request.id} stopped at its deadline')
    return api.Decline('mv2 stopped waiting, or the deadline passed, before GOAT could build everything it needed',
                       retry=True)
