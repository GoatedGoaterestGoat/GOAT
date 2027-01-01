"""`mv2 compaction`: show or set an agent's compaction: scheduler, summary trees, recent errors.

The CLI runs `run`; the plugin's settings screens (screens.py) call
`overview`, `save_settings`, `agent_view` and `set_scheduler` directly.
"""
from contextlib import contextmanager
import json
import signal
import sys
import threading

from multiverse.plugins import api
from multiverse.plugins.api import files

from . import support
from .engine import actions
from .engine import config as settings_file
from .engine import levels
from .engine.build import Build, Cancelled, Reporter
from .engine.config import IMAGE_MODES, SCHEDULERS
from .engine.pipeline import conversation, ended_count, plan as planned, preview as estimated, summary_plan
from .engine.store import Store

SAVED = object()  # agent_view previews the agent's saved scheduler


def configure(parser):
    parser.add_argument('agent')
    parser.add_argument('--scheduler', choices=list(SCHEDULERS),
                        help="Give the agent its own scheduler (default: the universe's)")
    parser.add_argument('--budget', type=int, help='Tokens the compacted conversation may keep (prompt text always stays)')
    parser.add_argument('--k', type=int, help='last_k_raw: how many recent turns stay whole')
    parser.add_argument('--recency-ratio', type=float, help='recency_boosted: weight of the newest turn')
    parser.add_argument('--recency-half-life', type=float, help='recency_boosted: turns until the weight halves')
    parser.add_argument('--image-mode', choices=IMAGE_MODES, help='Which prompt images a compaction keeps')
    parser.add_argument('--use-default', action='store_true', help="Return the agent to the universe's scheduler")
    parser.add_argument('--plan', action='store_true', help='Show how each turn would be compacted now')
    parser.add_argument('--build', action='store_true', help='Build the summary trees a compaction now needs')


def _changed_schedule(agent, scheduler, budget, k, recency_ratio, recency_half_life, image_mode):
    current, _ = settings_file.schedule_for(agent.directory, agent.settings)
    return settings_file.override(current, {'scheduler': scheduler, 'budget': budget, 'k': k, 'recency_ratio': recency_ratio,
                                            'recency_half_life': recency_half_life, 'image_mode': image_mode})


def _stderr(event):
    if event.get('event') == 'error':
        retry = f" (retry {event['attempt']}/{event['attempts']})" if event.get('retrying') else ''
        where = event.get('where') or f"turn {(event.get('turn') or '')[:8]}"
        print(f"error: {where}: {event['kind']}: {event['message']}{retry}", file=sys.stderr)
    elif event.get('event') == 'progress' and event.get('phase') == 'built':
        failed = event.get('failed') or 0  # a failed turn is finished, not built
        print(f"built {event['turns_done'] - failed}/{event['turns']} turn(s)" + (f', {failed} failed' if failed else ''),
              file=sys.stderr)
    elif event.get('event') in ('log', 'notice'):
        print(event['message'], file=sys.stderr)


def find_agent(root, agent):
    """The named agent's compaction context."""
    return support.open_agent(root, agent)


def run(root=None, *, agent, scheduler=None, budget=None, k=None, recency_ratio=None, recency_half_life=None,
        image_mode=None, use_default=False, plan=False, build=False):
    root = support.MV.universe(root).path
    try:
        target = find_agent(root, agent)
    except settings_file.NotConverted:
        raise
    except settings_file.Unusable as error:  # on, but its settings can't run a compaction now: say why, exit 1
        return {'ok': False, 'agent': agent, 'enabled': True, 'problem': str(error)}
    changing = any(value is not None for value in (scheduler, budget, k, recency_ratio, recency_half_life, image_mode))
    if use_default and changing:
        raise ValueError('Use either --use-default or scheduler options, not both')
    if use_default:
        settings_file.save_schedule(target.directory, None)
    elif changing:
        settings_file.save_schedule(target.directory, _changed_schedule(target, scheduler, budget, k,
                                                                        recency_ratio, recency_half_life, image_mode))
    schedule, origin = target.schedule()
    store = target.store
    status = store.status()
    result = {'agent': target.directory.name, 'harness': target.harness, 'enabled': target.settings.enabled,
              'unavailable': target.source.unavailable(),
              'scheduler': schedule.settings(), 'scheduler_from': origin,
              'builder': settings_file.describe(target.settings)['builder'], **_counts(target),
              'activity': status.get('activity'), **_failed(status.get('failures', {})),
              'recent_errors': status.get('errors', [])[-5:]}
    if target.settings.options:  # a harness's own settings (Codex's trigger_percent); read by its next launch
        result.update(settings=dict(target.settings.options), settings_apply='next launch')
    if not (plan or build):
        return result
    every = target.source.turns()
    turns = conversation(every)
    ended = ended_count(target.source, every, store.turn_end())
    rows = planned(turns, schedule, store, ended)
    if build:
        needed = lambda planned_rows: [turn for turn, row in zip(turns, planned_rows)
                                       if row['needs_tree'] and turn.root is None]
        cancel = threading.Event()
        with _interrupt_cancels(cancel, target.source):
            builder = Build(target.source, store, target.settings.builder, Reporter(store, _stderr), cancel)
            builder.place(turns)
            built = 0
            try:
                # The trees, then the span summaries a compaction now would use, so it need not wait for them; then
                # the trees the plan needs once the summaries' size is known (it comes off the budget).
                missing = needed(rows)
                failures = builder.turns(missing)
                built = len(missing) - len(failures)
                if not failures:
                    summaries = levels.Summaries(builder)
                    try:
                        summaries.ensure(turns, levels.layout(ended, builder.store.frame()))
                    except levels.SummaryFailed as error:
                        failures = {error.span.id: error.reason}
                    result['summaries_built'] = summaries.built
                    if summaries.built:
                        print(f"built {summaries.built} span summar{'y' if summaries.built == 1 else 'ies'}",
                              file=sys.stderr)
                if not failures:
                    missing = needed(planned(turns, schedule, store, ended))
                    failures = builder.turns(missing)
                    built += len(missing) - len(failures)
            except Cancelled:
                failures = {'*': 'cancelled'}
        result['built'] = built
        result['build_failures'] = failures
        result['ok'] = not failures  # mv2 exits 1 for a build with a failed turn or summary, or one cancelled
        result.update(_counts(target))  # and the status line learns the new count
        rows = planned(turns, schedule, store, ended)
    if plan:
        result['plan'] = rows
        result['summaries'] = summary_plan(turns, ended, store)
        result['turns'] = len(rows)
        result['dropped_turns'] = [{'turn': turn.id, 'reason': turn.dropped} for turn in every if turn.dropped]
        result['trees_missing'] = sum(1 for row in rows if row['needs_tree'] and not row['has_tree'])
    return result


@contextmanager
def _interrupt_cancels(cancel, source):
    """Ctrl-C while a build runs cancels it: each turn stops at its next step and the run in flight is stopped, and
    the build returns as cancelled. A KeyboardInterrupt would reach only this thread, while the builder's workers
    went on. A second Ctrl-C interrupts as usual. Outside the main thread (the dashboard) nothing changes."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.getsignal(signal.SIGINT)

    def stop(signum, frame):
        signal.signal(signal.SIGINT, previous)
        print('mv2 compaction: cancelling the build (Ctrl-C again to interrupt)', file=sys.stderr)
        cancel.set()
        source.cancel()
    signal.signal(signal.SIGINT, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _counts(target) -> dict:
    """`trees` and `turns`, as the status line says "trees N/M" (actions.counts), learned now; the status line's
    item and the stored copy the settings screen shows are written too. None while compaction is off or the
    conversation cannot be read; a busy moment is waited out, as by the plan beside them."""
    facts = {}
    actions.status(target, emit=facts.update, patient=True)
    return {'trees': facts.get('trees') if 'turns' in facts else None, 'turns': facts.get('turns')}


def _stored_counts(store) -> dict:
    """The last `trees` and `turns` the status learned (a screen refreshed every few seconds reads no transcript)."""
    counts = store.status().get('counts') or {}
    return {'trees': counts.get('trees'), 'turns': counts.get('turns')}


# Plugin API 1.13: what a plugin that is off in a universe may not read there (its agents). None before it.
DENIED = getattr(api, 'AccessDenied', ())
OFF_HERE = ("Compaction is off in this universe, so its agents aren't listed; turn it on to configure "
            'them.')


def _harnesses(root):
    """This universe's harnesses that support compaction: {name: family}."""
    found = {}
    for manifest in sorted((root / 'harnesses').glob('*/harness.json')):
        try:
            family = support.MV.harness_info(root, manifest.parent.name).family
        except DENIED:
            raise  # never read as a harness without compaction (AccessDenied is a ValueError)
        except (OSError, ValueError, KeyError):
            continue
        if support.builder_support(family) is not None:
            found[manifest.parent.name] = family
    return found


def _defaults(family):
    found = support.builder_support(family) if family else None
    return found[0] if found else {}


def _activity(store):
    activity = store.status().get('activity')
    if activity:
        return activity.get('phase') or 'busy'
    return 'building trees' if store.worker_holder() is not None else None


def overview(root=None):
    """The universe's compaction settings as written and in effect, its harnesses and its agents."""
    root = support.MV.universe(root).path
    path = settings_file.path(root)
    written, problem = {}, settings_file.NOT_CONVERTED if settings_file.not_converted(root) else None
    if path.exists():
        try:
            written = json.loads(path.read_text())
            if not isinstance(written, dict):
                written, problem = {}, f'{path}: not a JSON object'
        except (OSError, ValueError) as error:
            problem = f'{path}: {error}'
    try:
        loaded = settings_file.parse(written if path.exists() else {'schema': 2}, root)
    except ValueError as error:
        loaded, problem = settings_file.Config(), problem or f'{path}: {error}'
    families = _harnesses(root)
    shared = loaded.for_harness('')
    rows = []
    for name in sorted(set(families) | set(loaded.harnesses)):
        family, defaults = families.get(name), _defaults(families.get(name))
        settings = loaded.for_harness(name, defaults)
        state = support.state(root, name, family, loaded) if family is not None and not problem else (None, None)
        rows.append({'name': name, 'supported': family is not None, 'enabled': settings.enabled,
                     'opt_in': family in settings_file.OPT_IN,
                     'default': settings.default.settings(), 'builder': settings_file.describe(settings)['builder'],
                     'defaults': defaults, 'options': [key for key in defaults if key not in settings_file.BUILDER],
                     'settings': {key: {'value': settings.options.get(key, default), 'default': default}
                                  for key, (_, default) in settings_file._options_for(root, name).items()},
                     'problem': state[1]})
    members, note = [], None
    try:
        listed = support.MV.universe(root).agents()
    except DENIED:  # its settings can still be read and saved, to set it up before turning it on
        listed, note = [], OFF_HERE
    for item in listed:
        if item.harness not in families:
            continue
        directory = item.directory
        settings = loaded.for_harness(item.harness, _defaults(families[item.harness]))
        try:
            schedule, origin = settings_file.schedule_for(directory, settings)
        except ValueError:
            schedule, origin = settings.default, 'agent'
        store, status = Store(directory), Store(directory).status()
        errors = status.get('errors', [])
        members.append({'id': item.id, 'name': item.name, 'harness': item.harness, 'live': item.live,
                        'scheduler': schedule.settings(), 'scheduler_from': origin, **_stored_counts(store),
                        'activity': _activity(store), **_failed(status.get('failures', {}), counted=True),
                        'last_error': errors[-1].get('message') if errors else None})
    unknown = support.unknown_lines(root, support.unknown(loaded, families)) if not problem else []
    return {'universe': str(root), 'path': str(path), 'exists': path.exists(), 'schema': loaded.schema,
            'problem': problem, 'unknown': unknown, 'file': written,
            'enabled': shared.enabled, 'default': shared.default.settings(), 'harnesses': rows, 'agents': members,
            'agents_note': note,
            'schedulers': {name: list(fields) for name, fields in SCHEDULERS.items()}, 'image_modes': list(IMAGE_MODES)}


def save_settings(root=None, value=None):
    """Write plugin-settings/compaction.json once the whole file and every harness's own checks accept it.

    Returns the new overview. Refused while a pre-plugin compaction.json waits to
    be converted: settings written now would hide it for good.
    """
    root = support.MV.universe(root).path
    if settings_file.not_converted(root):
        raise ValueError(settings_file.NOT_CONVERTED)
    path = settings_file.path(root)
    if isinstance(value, dict) and 'schema' not in value:
        value = {'schema': 2, **value}
    loaded = settings_file.parse(value, root)
    if loaded.schema != 2:
        raise ValueError(f'{path} holds schema 2 settings')
    for name, family in _harnesses(root).items():
        problem = support.refusal(root, name, family, loaded)
        if problem:
            raise ValueError(problem)
    files.write_json(path, value)
    return overview(root)


def agent_view(root=None, *, agent, scheduler=SAVED, preview=True):
    """One agent's compaction: its status, its scheduler, and the plan `scheduler` would make (nothing is saved).

    `scheduler` is SAVED for the agent's own setting, None for the default it
    would follow, or scheduler settings to try. `failures` says why each turn
    whose build is still failed failed, as 'turn <n>: <reason>'.
    """
    root = support.MV.universe(root).path
    target = find_agent(root, agent)
    written, origin = settings_file.schedule_for(target.directory, target.settings)
    if scheduler is SAVED:
        trying = written
    elif scheduler is None:
        trying = target.settings.default
    else:
        trying = settings_file.parse_schedule(scheduler)
    store, status = target.store, target.store.status()
    try:
        name = files.read_json(target.directory / 'properties.json').get('name')
    except (OSError, ValueError):
        name = None
    result = {'agent': target.directory.name, 'name': name, 'harness': target.harness, 'enabled': target.settings.enabled,
              'unavailable': target.source.unavailable(), 'scheduler': written.settings(), 'scheduler_from': origin,
              'default': target.settings.default.settings(), **_stored_counts(store),
              'activity': _activity(store), **_failed(status.get('failures', {}), counted=True),
              'recent_errors': status.get('errors', [])[-5:]}
    failed = status.get('failures', {})
    if not preview:
        # Numbering failed turns needs the turns; read them only when some failed.
        result['failures'] = _failures(failed, conversation(target.source.turns(patient=False)) if failed else [])
        return result
    schedule = target.effective(trying)
    every = target.source.turns(patient=False)
    turns = conversation(every)
    result['failures'] = _failures(failed, turns)
    estimate = estimated(turns, schedule, store, ended_count(target.source, every, store.turn_end()))
    rows = estimate['rows']
    if target.settings.enabled:  # the same "trees N/M" as the status line, from the turns read here
        ended = {turn.id for turn in target.source.completed(turns, store.turn_end())}
        completed = [row for row in rows if row['turn'] in ended]
        result.update(trees=sum(1 for row in completed if row['has_tree'] or not row['leaves']), turns=len(completed))
    result['plan'] = rows
    result['summaries'] = estimate['summaries']
    result['summary'] = {'turns': len(turns), 'summarized': sum(1 for row in rows if not row['raw']),
                         'trees_missing': sum(1 for row in rows if row['needs_tree'] and not row['has_tree']),
                         'span_summaries': len(estimate['summaries']),
                         'summaries_missing': sum(1 for row in estimate['summaries'] if not row['built']),
                         'dropped_turns': len(every) - len(turns), 'tokens_before': estimate['tokens_before'],
                         'tokens_after': estimate['tokens_after'], 'after_partial': estimate['after_partial']}
    return result


def _failed(failures: dict, counted=False) -> dict:
    """The status record's failures, a turn's apart from a span summary's (levels.named): 'failed_turns' and
    'failed_summaries', as dicts or, `counted`, as counts."""
    turns = {key: entry for key, entry in failures.items() if levels.named(key) is None}
    summaries = {key: entry for key, entry in failures.items() if levels.named(key) is not None}
    if counted:
        return {'failed_turns': len(turns), 'failed_summaries': len(summaries)}
    return {'failed_turns': turns, 'failed_summaries': summaries}


def _failures(failed: dict, turns) -> list[str]:
    """Each turn whose build is still failed, as 'turn <n>: <reason>', numbered as the plan numbers turns, and each
    span summary as 'summary of turns <first>-<last>: <reason>'.

    A failed turn no longer in the conversation is named by its id instead.
    """
    position = {turn.id: index for index, turn in enumerate(turns, 1)}
    ordered = sorted(failed.items(), key=lambda item: (position.get(item[0], len(position) + 1), item[0]))
    named = lambda key: levels.named(key) or f"turn {position[key] if key in position else key[:8]}"
    return [f"{named(turn_id)}: {(entry or {}).get('reason') or 'failed'}" for turn_id, entry in ordered]


def set_scheduler(root=None, *, agent, scheduler):
    """Give the agent its own scheduler, or with None return it to the default; returns agent_view without a plan."""
    root = support.MV.universe(root).path
    target = find_agent(root, agent)
    settings_file.save_schedule(target.directory, None if scheduler is None else settings_file.parse_schedule(scheduler))
    return agent_view(root, agent=agent, preview=False)

