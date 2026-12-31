"""One compaction: span summaries for the oldest turns, then allocate, make sure the needed trees exist, expand
and render."""
from dataclasses import dataclass, replace
import threading

from . import config as settings_file
from . import levels
from .build import Build, Reporter
from .config import Schedule, Settings
from .model import Turn, estimate_tokens
from .protocol import CompactionSource
from .schedule import allocate, frontier_for, frontier_tokens, kept_raw, needs_tree, unanswered
from .store import Store


class CompactionError(Exception):
    """A compaction that cannot go ahead; the conversation stays as it is."""


class Uncovered(CompactionError):
    """What the source read does not cover the live session (a gap in the harness's record, live messages it
    lacks, another session than the one it reads), so installing would replace the conversation with the part it
    does cover. It fails like any other compaction: while tree compaction is on, the harness's own compaction never
    runs in its place. The message says why, and what would let the session compact again."""


@dataclass
class Agent:
    """One agent's compaction context: its directory, settings and transcript source."""
    root: object
    directory: object
    harness: str
    settings: Settings
    source: CompactionSource

    @property
    def store(self) -> Store:
        return Store(self.directory)

    def schedule(self, changes: dict | None = None) -> tuple[Schedule, str]:
        """The agent's scheduler in effect and where it came from (`agent` or `universe`).

        `changes` are one-off scheduler settings (a compaction command's
        arguments) applied on top; the origin is then `arguments`.
        """
        schedule, origin = settings_file.schedule_for(self.directory, self.settings)
        if changes:
            schedule, origin = settings_file.override(schedule, changes), 'arguments'
        return self.effective(schedule), origin

    def effective(self, schedule: Schedule) -> Schedule:
        """`schedule` as this harness applies it: prompt images dropped when it cannot keep them."""
        return schedule if self.source.keeps_images else replace(schedule, image_mode='drop_all')


def open_agent(root, directory, harness, source: CompactionSource) -> Agent:
    """The agent's compaction context, given its harness's compaction source for its session.

    The caller finds the agent and its source (support.open_agent), so the
    engine depends on no harness. The source supplies its builder defaults and
    checks the builder settings.
    """
    settings = settings_file.load(root).for_harness(harness, source.builder_defaults)
    if settings.enabled:  # off for the harness, its builder is never used: an off choice is never refused for it
        try:
            source.check_builder(settings.builder)
        except ValueError as error:
            raise settings_file.Unusable(f'{settings_file.path(root)}: harnesses.{harness}.builder: {error}') from error
    return Agent(root, directory, harness, settings, source)


def conversation(turns: list[Turn]) -> list[Turn]:
    """The turns compaction works on: every turn the harness did not mark as dropped."""
    return [turn for turn in turns if not turn.dropped]


def ended_count(source: CompactionSource, every: list[Turn], marker: str | None) -> int:
    """How many conversation turns have ended (the turn-end marker's prefix): the count span summaries are laid out
    by. Every caller (a compaction, the background builder, the plan, the preview, --build) lays them over
    conversation(every) by this count, so all agree on which turns each summary covers. The completed turns, a
    filter that leaves out a turn mv2 never marks finished (a typed /rename), shift every position after it."""
    return len(conversation(source.ended(every, marker)))


def summary_plan(turns: list[Turn], ended: int | None, store: Store | None = None,
                 cache: 'levels.Cache | None' = None) -> list[dict]:
    """The span summaries a compaction now would use (levels.layout over the `ended` turns): each one's turns, its
    level, whether it is built (and still holds, levels.Cache) and, when it is, its size."""
    cache = cache or (levels.Cache(store) if store is not None else None)
    rows = []
    for span in levels.layout(ended or 0, store.frame() if store is not None else levels.Frame()):
        record = cache.record(turns, span) if cache is not None else None
        rows.append({'summary': span.key, 'level': span.level, 'first': span.first, 'last': span.last,
                     'built': record is not None, 'tokens': record['tokens'] if record else None})
    return rows


def _summarized(turns: list[Turn], span, cache: 'levels.Cache | None') -> set[int]:
    """The positions in `span` a built summary covers: the span's own, else its children's, down to 100 turns.
    A turn there needs no tree: nothing built from it is still to be built."""
    if cache is not None and cache.record(turns, span) is not None:
        return set(range(span.start, span.end))
    return set().union(*(_summarized(turns, child, cache) for child in span.children()))


def plan(turns: list[Turn], schedule: Schedule, store: Store | None = None, ended: int | None = None) -> list[dict]:
    """Per turn: its size, its share, whether it stays raw and whether its tree exists. With `ended`, the number of
    turns that have ended, the oldest turns are planned as the span summaries that would stand for them: such a
    turn's row names its summary (`summary`, as 'first–last'), and it needs its tree only while no built summary
    covers it."""
    spans = levels.layout(ended or 0, store.frame() if store is not None else levels.Frame())
    start = spans[-1].end if spans else 0
    cache = levels.Cache(store) if store is not None else None
    done = set().union(*(_summarized(turns, span, cache) for span in spans))
    built = sum(row['tokens'] or 0 for row in summary_plan(turns, ended, store, cache))
    planned, waiting = unanswered(turns[start:])
    shares, images = allocate(planned, replace(schedule, budget=max(0, schedule.budget - built
                                                                   - frontier_tokens(waiting))))
    planned = {turn.id: turn for turn in planned}
    rows = []
    for position, turn in enumerate(turns):
        mine = planned.get(turn.id, turn)  # the newest turn without what nothing has answered yet
        has_tree = store.load_tree(mine) if store is not None else mine.root is not None
        row = {'turn': turn.id, 'prompt': turn.prompt.preview if turn.prompt else '', 'leaves': len(turn.leaves),
               'tokens': turn.tokens, 'omitted': turn.omitted, 'has_tree': has_tree}
        if position < start:
            span = next(span for span in spans if span.start <= position < span.end)
            row.update(share=0, raw=False, summary=f'{span.first}–{span.last}', prompt_images=None,
                       needs_tree=position not in done and len(turn.leaves) > 1)
        else:
            share, cut = shares[turn.id], planned[turn.id]
            row.update(share=share, raw=kept_raw(cut, share), needs_tree=needs_tree(cut, share),
                       prompt_images='kept' if turn.id in images else 'dropped' if turn.prompt and turn.prompt.images
                       else None)
        rows.append(row)
    return rows


def preview(turns: list[Turn], schedule: Schedule, store: Store, ended: int | None) -> dict:
    """A compaction now, estimated without building anything: its plan rows and summaries, and its tokens before and
    after. `after_partial`: a summary or tree it needs is not built yet, so its size is left out of `tokens_after`."""
    rows = plan(turns, schedule, store, ended)
    summaries = summary_plan(turns, ended, store)
    rest, waiting = unanswered(turns[summaries[-1]['last']:] if summaries else turns)
    budget = max(0, schedule.budget - sum(row['tokens'] or 0 for row in summaries) - frontier_tokens(waiting))
    shares, images = allocate(rest, replace(schedule, budget=budget))
    before = sum((turn.prompt.tokens if turn.prompt else 0) + turn.tokens + turn.omitted for turn in turns)
    after = sum(row['tokens'] or 0 for row in summaries) + frontier_tokens(waiting)
    if waiting:
        store.load_tree(rest[-1])
    partial = any(not row['built'] for row in summaries)
    for turn in rest:
        prompt = turn.prompt.tokens if turn.prompt else 0
        after += prompt - (turn.prompt.images if turn.prompt and turn.id not in images else 0)
        if turn.root is not None or not needs_tree(turn, shares[turn.id]):
            after += frontier_tokens(frontier_for(turn, shares[turn.id]))
        else:
            partial = True
    return {'rows': rows, 'summaries': summaries, 'tokens_before': before, 'tokens_after': after,
            'after_partial': partial}


def compact(agent: Agent, offered, reporter: Reporter, cancel: threading.Event | None = None,
            changes: dict | None = None, session: str | None = None):
    """The installable payload of the agent's conversation compacted by its scheduler.

    `changes` are one-off scheduler settings for this compaction only. `session`
    is the harness's id for the session it runs, as its install trigger said:
    when it is not the one the source reads (the agent was resumed into another
    session in its pane), the compaction fails (Uncovered). Raises
    CompactionError when it cannot be made in full: nothing partial is ever
    returned for installing.
    """
    try:
        schedule, origin = agent.schedule(changes)
    except ValueError as error:  # the agent's own scheduler file is damaged: say so, as documented
        raise CompactionError(str(error)) from error
    bound = agent.source.session_id()
    if session and bound and session != bound:  # the harness runs another session than the one the source reads
        raise Uncovered(f'this pane runs {agent.harness} session {session[:8]}, not the session mv2 recorded for '
                        f'the agent ({bound[:8]}), so compaction cannot read this session; turning tree compaction '
                        f'off for the {agent.harness} harness lets the harness compact it')
    every = agent.source.turns(offered)
    agent.source.verify(offered)
    turns = conversation(every)
    if not turns:
        raise CompactionError('There is no conversation to compact yet')
    store = agent.store
    build = Build(agent.source, store, agent.settings.builder, reporter, cancel)
    build.place(turns)
    # The oldest turns as span summaries, once enough turns have completed after them (levels.py); a summary
    # not built yet is built now, and one that cannot be built stops the compaction, as a tree does.
    spans = levels.layout(ended_count(agent.source, every, store.turn_end()), store.frame())
    summaries = []
    if spans:
        try:
            texts = levels.Summaries(build).ensure(turns, spans)
        except levels.SummaryFailed as error:
            raise CompactionError(f'Could not build the {error.span.where}: {error.reason}') from error
        summaries = [levels.message(span, texts[span.key]) for span in spans]
    rest, waiting = unanswered(turns[spans[-1].end:] if spans else turns)
    summary_tokens = sum(estimate_tokens(text) for text in summaries)
    kept = summary_tokens + frontier_tokens(waiting)
    shares, images = allocate(rest, replace(schedule, budget=max(0, schedule.budget - kept)))
    for turn in rest:
        store.load_tree(turn)
    missing = [turn for turn in rest if needs_tree(turn, shares[turn.id]) and turn.root is None]
    if missing:
        reporter.info(f'building {len(missing)} missing summary tree(s)')
        failures = build.turns(missing)
        if failures:
            reasons = '; '.join(f'{build.name(turn_id)}: {reason}' for turn_id, reason in failures.items())
            raise CompactionError(f'Could not build {len(failures)} summary tree(s): {reasons}')
    frontiers = {turn.id: frontier_for(turn, shares[turn.id]) for turn in rest}
    if waiting:
        frontiers[rest[-1].id] += waiting
    payload = agent.source.render(rest, frontiers, offered, images, summaries)
    prompts = sum(turn.prompt.tokens for turn in rest if turn.prompt)
    dropped_images = sum(turn.prompt.images for turn in rest if turn.prompt and turn.id not in images)
    stats = {'turns': len(turns),
             'summarized': len(turns) - len(rest) + sum(1 for turn in rest if not kept_raw(turn, shares[turn.id])),
             'span_summaries': len(spans), 'dropped_turns': len(every) - len(turns),
             'tokens_before': sum(turn.prompt.tokens for turn in turns if turn.prompt)
                              + sum(turn.tokens + turn.omitted for turn in turns),
             'tokens_after': summary_tokens + prompts - dropped_images
                             + sum(frontier_tokens(frontier) for frontier in frontiers.values()),
             'scheduler': schedule.settings(), 'scheduler_from': origin}
    return payload, stats
