"""Building summary trees: the merge loop, its retries, and many turns at once.

One turn's tree is built by asking the harness for one merge at a time until a
single root covers the turn. Two kinds of retry apply:

- A merge call that is rate limited or overloaded waits and is repeated, up to
  `rate_limit.retries` times with waits growing from `first` by `multiplier`
  to `max` seconds. Running out of these fails the turn.
- Any other failed merge (a refusal, an unusable reply, a crash) is retried at
  once, from the frontier reached so far, up to `turn_retries` times per turn.
- A turn still refused after those retries continues with `fallback_model`
  (when set, and the harness runs it), from the frontier reached, with its retries counted afresh.

Every error is reported in build.log, including those that a retry later recovers
from. A refusal gets two notices for the person (Refusals): one when the turn is
first refused, and one with the outcome.
Turns are built by at most `concurrency` workers; each takes the turn's lock,
so two processes never build the same turn, and a caller that needs a turn
another process is building can wait for it.
"""
from concurrent.futures import ThreadPoolExecutor
import contextvars
from dataclasses import replace
import json
import sys
import threading
import traceback

from .config import Builder
from .model import Node, Turn, estimate_tokens
from .protocol import CompactionSource, MergeError
from .store import AgentGone, Store


def fallback(source: CompactionSource, builder: Builder, failures: int, where: str, reporter) -> Builder | str:
    """The builder to go on with when `builder.model` still refuses after its retries, on its fallback model; or, when
    there is none to go on with, why not, as a clause for the notice (none set, or one this harness won't run, which
    build.log then names). Trees and span summaries both ask here, so neither runs a model the harness would refuse."""
    model = builder.fallback_model
    if not model:
        default = (getattr(source, 'builder_defaults', None) or {}).get('fallback_model')
        # The command in backticks: the notice's full stop must not look like part of the model's name when copied.
        return 'no backup model is set' + (f'. Set one with `mv2 plugins settings compaction --set harnesses.'
                                           f'{source.harness}.builder.fallback_model={default}`' if default else '')
    unused = (f'the backup model {model} is the model itself' if model == builder.model
              else source.fallback_problem(builder))
    # build.log only: the person's notice says it once (Refusals), and the failure says why it can't.
    if unused is not None:
        reporter.store.log(f'{where}: {builder.model} refused {_times(failures)}; the fallback {model} is not used: {unused}')
        return unused
    reporter.store.log(f'{where}: {builder.model} refused {_times(failures)}; continuing with {model}')
    return replace(builder, model=model)


def _times(count: int) -> str:
    return f'{count} time' if count == 1 else f'{count} times'


class Refusals:
    """The person's notices for one turn's or summary's refusals: one when the model first refuses it, and one with
    the outcome; every try is in build.log (the user's choice, 2026-12-06). The outcome is the backup model taking
    over, or the reason the turn fails, which the compaction's failure then says, so it is never shown twice.
    `named` is what was refused ("the summary of turn 1,234 of 1,903"), `title` the outcome's subject ("Turn 1,234")."""

    def __init__(self, build, named: str, title: str):
        self.build, self.named, self.title = build, named, title
        self.first = None  # who refused it first, and how: ("Sonnet 5.5", "flagged")

    def refused(self, error: MergeError, builder: Builder, failures: int, retrying: bool, where: str):
        """After a refused try: None to try again, a Builder to go on with, or why it fails (str)."""
        settings, reporter = self.build.settings, self.build.reporter
        on_backup = builder.model != settings.model
        flagged = getattr(error, 'flagged', None)
        verb = 'flagged' if flagged else 'refused'
        if self.first is None and not on_backup:
            self.first = (flagged or builder.model, verb)
            if retrying:
                who = f"{flagged}'s safeguards" if flagged else builder.model
                left = settings.turn_retries - failures + 1  # an earlier failure of another kind used some
                reporter.notice(f'{who} {verb} {self.named}. Trying again (up to {_times(left)}).')
        if retrying:
            return None
        if on_backup:
            return f'{self.first[0] if self.first else settings.model} and the backup {builder.model} both refused it'
        switched = fallback(self.build.source, builder, failures, where, reporter)
        if isinstance(switched, str):
            who = f"{flagged}'s safeguards" if flagged else builder.model
            return f'{who} {verb} it {_times(failures)}, and {switched}'
        again = f'still {verb} after {failures - 1} more {"try" if failures == 2 else "tries"}' if failures > 1 else verb
        reporter.notice(f'{self.title}: {again}; the backup model {switched.model} takes over (setting: '
                        f'harnesses.{self.build.source.harness}.builder.fallback_model).')
        return switched


class BuildFailed(Exception):
    def __init__(self, turn_id: str, reason: str):
        super().__init__(reason)
        self.turn_id, self.reason = turn_id, reason


class Cancelled(Exception):
    """The caller stopped the build (Esc during /compact, or a signal)."""


class Reporter:
    """Where build events go: the agent's log and status, and an optional live listener.

    `emit` receives each event as a dict; the install entry point writes them as
    JSON lines for the harness to show while it waits.
    """

    def __init__(self, store: Store, emit=None):
        self.store, self.emit_to = store, emit
        self._lock = threading.Lock()

    def emit(self, event: dict):
        if self.emit_to is not None:
            with self._lock:
                self.emit_to(event)

    def info(self, message: str):
        self.store.log(message)
        self.emit({'event': 'log', 'message': message})

    def notice(self, message: str):
        """A line for the person, shown as it happens (Refusals); build.log has it too."""
        self.store.log(message)
        self.emit({'event': 'notice', 'message': message})

    def progress(self, **values):
        self.emit({'event': 'progress', **values})

    def error(self, turn: Turn | None, message: str, *, kind: str, retrying: bool, attempt: int | None = None,
              attempts: int | None = None, wait: float | None = None):
        where = getattr(turn, 'where', None) or (f'turn {turn.id[:8]}' if turn else 'compaction')
        detail = f'{where}: {kind}: {message}'
        if retrying:
            detail += f' (retry {attempt}/{attempts}' + (f' in {wait:.0f}s)' if wait else ' now)')
        self.store.log(detail)
        entry = {'turn': turn.id if turn else None, 'where': where, 'kind': kind, 'message': message, 'retrying': retrying,
                 'attempt': attempt, 'attempts': attempts, 'wait': wait}
        try:
            self.store.add_error(entry)
        except OSError:
            pass
        self.emit({'event': 'error', **entry})


def json_lines(stream=None):
    """An `emit` that writes one JSON object per line and flushes it."""
    out = stream or sys.stdout

    def emit(event):
        out.write(json.dumps(event, ensure_ascii=False) + '\n')
        out.flush()
    return emit


class Build:
    def __init__(self, source: CompactionSource, store: Store, settings: Builder, reporter: Reporter,
                 cancel: threading.Event | None = None):
        self.source, self.store, self.settings, self.reporter = source, store, settings, reporter
        self.cancel = cancel or threading.Event()
        self._counts = threading.Lock()
        self.done = 0
        self.total = 0
        self.built = 0

    def _check(self):
        """Stop when cancelled, or when the agent is gone (no more model calls for it)."""
        if self.cancel.is_set() or self.store.gone:
            raise Cancelled()

    def _merge(self, turn: Turn, frontier, builder: Builder):
        return self._call(turn, lambda chosen: self.source.merge(turn, frontier, chosen), builder)

    def _call(self, subject, call, builder: Builder):
        """One model call for `subject` (a turn, or a summary's span), waiting out rate limits as the builder
        settings say; other errors go to the caller."""
        attempt = 0
        limits = builder.rate_limit
        while True:
            self._check()
            try:
                return call(builder)
            except MergeError as error:
                self._check()
                if error.kind == 'cancelled':
                    raise Cancelled() from error
                if error.kind != 'rate_limit':
                    raise
                attempt += 1
                if attempt > limits.retries:
                    self.reporter.error(subject, str(error), kind=error.kind, retrying=False)
                    raise BuildFailed(subject.id, f'still rate limited after {limits.retries} retries: {error}') from error
                wait = limits.wait(attempt, error.retry_after)
                self.reporter.error(subject, str(error), kind=error.kind, retrying=True, attempt=attempt,
                                    attempts=limits.retries, wait=wait)
                if self.cancel.wait(wait):
                    raise Cancelled() from error

    def place(self, turns: list[Turn]):
        """The conversation's turns, so notices can say "turn 1,234 of 1,903" (span summaries count the same way)."""
        self._numbers, self._count = {turn.id: number for number, turn in enumerate(turns, 1)}, len(turns)

    def name(self, turn_id: str, *, of: bool = False) -> str:
        """How the person's notices name a turn: its place in the conversation, else its ID."""
        number = getattr(self, '_numbers', {}).get(turn_id)
        if number is None:
            return f'turn {turn_id[:8]}'
        return f'turn {number:,}' + (f' of {self._count:,}' if of else '')

    def tree(self, turn: Turn, position: int = 1):
        """Build one turn's tree; returns (root, merges) or raises BuildFailed/Cancelled."""
        frontier = list(turn.leaves)
        merges, next_id, failures, steps = [], 0, 0, 0
        limit = 3 * len(frontier)
        builder = self.settings
        named = self.name(turn.id)
        refusals = Refusals(self, f'the summary of {self.name(turn.id, of=True)}', named[0].upper() + named[1:])
        while len(frontier) > 1:
            self._check()
            if steps >= limit:
                raise BuildFailed(turn.id, f'no root after {steps} merges')
            try:
                merge = self._merge(turn, frontier, builder)
                if (not 0 <= merge.start < merge.end <= len(frontier) or merge.end - merge.start < 2
                        or not merge.summary.strip()):
                    raise MergeError('invalid', f'the model chose [{merge.start}, {merge.end}) of a '
                                                f'{len(frontier)}-entry frontier, or wrote no summary')
            except MergeError as error:
                self._check()
                failures += 1
                retrying = error.kind not in ('usage_limit', 'cannot_run') and failures <= self.settings.turn_retries
                self.reporter.error(turn, str(error), kind=error.kind, retrying=retrying, attempt=failures,
                                    attempts=self.settings.turn_retries)
                if error.kind == 'refused':
                    outcome = refusals.refused(error, builder, failures, retrying, f'turn {turn.id[:8]}')
                    if isinstance(outcome, str):
                        raise BuildFailed(turn.id, outcome) from error
                    if outcome is not None:
                        builder, failures = outcome, 0
                    continue
                if not retrying:  # "failed" says nothing the line around it does not
                    raise BuildFailed(turn.id, str(error) if error.kind == 'failed' else f'{error.kind}: {error}') from error
                continue
            summary = merge.summary.strip()
            node = Node(next_id, frontier[merge.start:merge.end], summary, estimate_tokens(summary))
            frontier = [*frontier[:merge.start], node, *frontier[merge.end:]]
            merges.append({'step': steps, 'start': merge.start, 'end': merge.end, 'node': next_id,
                           'frontier': len(frontier), 'model': builder.model})
            next_id += 1
            steps += 1
            self.reporter.progress(phase='building', turn=turn.id, turn_number=position, turns=self.total,
                                   turns_done=self.done, merges=steps, merges_left=len(frontier) - 1)
        return frontier[0], merges

    def turns(self, turns: list[Turn], *, wait: bool = True, skip=None) -> dict[str, str]:
        """Make sure each turn has a tree; returns {turn id: reason} for the turns that failed.

        With `wait`, a turn another process is building is waited for; without
        it (the background builder) that turn is left to its builder. `skip`
        may decide to leave a turn alone (a background retry backoff).
        """
        pending = [turn for turn in turns if len(turn.leaves) > 1 and not self.store.load_tree(turn)]
        self.total, self.done, self.built, self.failed = len(pending), 0, 0, 0
        failures: dict[str, str] = {}
        if not pending:
            return failures

        def finish(failed=False):
            with self._counts:
                self.done += 1
                self.failed += bool(failed)
            self.reporter.progress(phase='built', turns_done=self.done, turns=self.total, failed=self.failed)

        def one(position, turn):
            if skip is not None and skip(turn):
                finish()
                return
            announced = False
            while True:
                self._check()
                held = self.store.turn_lock(turn.id, 'install' if wait else 'background')
                if held is not None:
                    with held:
                        if self.store.load_tree(turn):
                            finish()
                            return
                        self.store.log(f'turn {turn.id[:8]}: building ({len(turn.leaves)} leaves)')
                        try:
                            root, merges = self.tree(turn, position)
                        except BuildFailed as error:
                            failures[turn.id] = error.reason
                            self.store.set_failure(turn.id, error.reason)
                            self.store.log(f'turn {turn.id[:8]}: failed: {error.reason}')
                            finish(failed=True)
                            return
                        self.store.save_tree(turn, root, harness=self.source.harness, model=self.settings.model,
                                             effort=self.settings.effort, merges=merges)
                        self.store.set_failure(turn.id, None)
                        self.store.log(f'turn {turn.id[:8]}: built in {len(merges)} merges')
                        with self._counts:
                            self.built += 1
                        finish()
                        return
                if not wait:
                    finish()
                    return
                if not announced:
                    holder = self.store.turn_holder(turn.id) or {}
                    self.reporter.progress(phase='waiting', turn=turn.id, turn_number=position, turns=self.total,
                                           turns_done=self.done, holder=holder.get('purpose'))
                    announced = True
                if self.cancel.wait(1.0):
                    raise Cancelled()
                if self.store.load_tree(turn):
                    finish()
                    return

        def guarded(position, turn):
            try:
                one(position, turn)
            except Cancelled:
                raise
            except AgentGone as error:  # its folder went while we built: stop, writing nothing
                raise Cancelled() from error
            except Exception as error:  # a bug must fail this turn, not leave the others hanging
                failures[turn.id] = f'unexpected error: {error}'
                self.store.log(f'turn {turn.id[:8]}: unexpected error:\n{traceback.format_exc()}')
                self.reporter.error(turn, str(error), kind='failed', retrying=False)

        with ThreadPoolExecutor(max_workers=self.settings.concurrency) as pool:
            # Each worker runs in a copy of this thread's context: mv2 bounds the model runs of a plugin answering its
            # history request there (plugin API 1.30), and a worker outside it would escape the deadline.
            futures = [pool.submit(contextvars.copy_context().run, guarded, position, turn)
                       for position, turn in enumerate(pending, 1)]
            cancelled = None
            for future in futures:
                try:
                    future.result()
                except Cancelled as error:
                    self.cancel.set()
                    cancelled = error
            if cancelled:
                raise cancelled
        return failures
