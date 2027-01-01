"""Tree compaction as a bundled plugin (docs/plugins.md, "Moving compaction into a plugin").

The plugin's own code: engine/ (harness-neutral: settings, schedulers, trees,
building, compaction, the helper actions), sources/ (each harness family's
compaction source), support.py (which harnesses it supports), command.py
(`mv2 compaction`), screens.py (its settings under the dashboard's P) and
claude/ (its Claude plugin, which answers /compact). register() wires them to
mv2 and keeps the API object in support.MV; nothing here imports mv2 beyond
multiverse.plugins.api and multiverse.plugins.ui. A universe's pre-plugin
compaction.json (the manifest's settings.legacy) is converted on first use
(migrate() below); until then the plugin fails closed and Claude compacts
natively.
"""
from datetime import datetime
from functools import partial
import json
from pathlib import Path
import re

from multiverse.plugins import api

from . import command, support
from .engine import actions, config
from .support import builder_support, state

# Claude's own compaction is refused only when the guard means it: exit 2, for a session
# whose tree compaction should answer. Any other outcome lets Claude compact, the plugin
# being missing, off or broken included (the helper runner exits 1 for those), so a
# subagent's own compaction is never blocked by a plugin that cannot load. MV2_SOURCE (the
# running mv2's import root) goes first on PYTHONPATH for this one child, unless it is already
# first there, so the guard runs the mv2 that launched the agent, not whatever mv2 the
# interpreter has installed. The same rule as the multiverse mod's own callbacks.
GUARD = ('mv2_path=$PYTHONPATH; if [ -n "$MV2_SOURCE" ]; then case "$mv2_path" in '
         '"$MV2_SOURCE"|"$MV2_SOURCE":*) ;; *) mv2_path="$MV2_SOURCE${mv2_path:+:$mv2_path}" ;; esac; fi; '
         'PYTHONPATH="$mv2_path" "${MV2_PYTHON:-python3}" -m multiverse.plugins run compaction guard; '
         '[ $? = 2 ] && exit 2; exit 0')
# The helper actions harness integrations run (`python -m multiverse.plugins run compaction ACTION`).
ACTIONS = actions.ACTIONS


def launch(info):
    """A bridged Claude launch: MV2_COMPACTION and the guard while compaction is on, or why it is not.

    While compaction is on and something is wrong with it, the agent must not
    start (the user, 2026-12-02): a `problem` here makes mv2 refuse the launch.
    Two are GOAT's own: a compaction.json not converted yet, and a builder model
    or effort the harness won't run. mv2 itself refuses for a settings file GOAT
    can't use. The second still brings the guard, so an mv2 from before that rule
    fails each compaction and never lets Claude's own run. None where compaction
    is off for this harness: the agent starts without it.
    """
    if info.universe is None or not info.bridge:
        return None
    settings, problem = state(info.universe, info.harness, info.family)
    if problem and settings is None:
        _clear_item(info)
        return api.Contribution(problem=f"Compaction can't run until this is fixed: {problem}")
    if settings is None or not settings.enabled:
        _clear_item(info)
        return None
    return api.Contribution(environment={'MV2_COMPACTION': '1'},
                            claude_settings={'hooks': {'PreCompact': [{'hooks': [{'type': 'command', 'command': GUARD}]}]}},
                            problem=f'Compaction fails until this is fixed: {problem}' if problem else None)


def history_preflight(harness, universe, *, family):
    """Resolve opt-in by definition name before either a plain or a bridged launch can start."""
    settings, problem = state(universe, harness, family, require_catalog=True)
    if problem:
        raise api.Error(problem)
    if not settings.enabled:
        raise api.Error(f'Tree compaction was turned off for {harness}')
    if 'trigger_percent' in settings.options:
        return api.HistoryPolicy(trigger_percent=settings.options['trigger_percent'])


def _clear_item(info):
    """Compaction is off for this launch, so its hooks will not rewrite the agent's status-line item: remove the
    one an earlier launch left ("trees 51/52 · building" would otherwise stay on the line)."""
    try:
        support.MV.statusline.write(Path(info.universe) / 'state' / 'agents' / info.agent_id, 'compaction', '')
    except Exception:  # best effort: the launch goes on either way
        pass


def capability(mv, info):
    """Whether this session compacts with trees, and why not; every harness answers, as core's own capabilities do."""
    if builder_support(info.family) is None:
        return api.Capability('unavailable', 'This harness has no tree compaction')
    if info.family in support.answered():
        settings, problem = state(info.universe, info.harness, info.family)
        if problem:
            return api.Capability('error', problem)
        if not settings.enabled:
            return api.Capability('unavailable', f'Off for {info.harness} in the compaction settings')
        if info.state != 'running' or info.history != 'compaction':
            return api.Capability('unavailable', 'Needs a qualified launch with protected session storage')
        why = _not_in_launch(info, 'history')
        if why:
            return api.Capability('unavailable', why)
        return api.Capability('supported', mechanism='idle-checkpoint')
    if not mv.harness_info(info.universe, info.harness).bridge:
        return api.Capability('unavailable', 'Needs the multiverse mod: remove "inbox_bridge": false from harness.json')
    settings, problem = state(info.universe, info.harness, info.family)
    if problem and settings is None:
        return api.Capability('error', f"{problem}; agents won't start until this is fixed")
    if problem and settings.enabled:
        return api.Capability('error', f"{problem}; until this is fixed, agents won't start, compaction fails, and "
                                       "Claude's own compaction does not run in its place")
    if not settings.enabled:
        return api.Capability('unavailable', f'Off for {info.harness} in {config.path(info.universe).relative_to(info.universe)}')
    if info.state == 'running':
        why = _not_in_launch(info)
        if why:
            return api.Capability('error', f'{why}; restart the agent to use compaction')
    return api.Capability('supported', mechanism='claude-mod-session-compact')


def _not_in_launch(info, marker='claude_settings'):
    """Why the running launch has no tree compaction, from compaction's own entry in its plugins record, or None.

    Its fallback note can hold other plugins' problems and the harness's own notes,
    so it is not read. A launch with no plugins record at all is from before
    compaction became a plugin: it has no tree compaction until it restarts.
    """
    record = info.plugins.get('plugins') if isinstance(info.plugins, dict) else None
    if not isinstance(record, dict):
        return 'this session was launched before compaction became a plugin'
    mine = record.get('compaction')
    if not isinstance(mine, dict):
        return 'compaction was not on when this session launched'
    if marker in (mine.get('added') or []):
        return None
    return mine.get('problem') or mine.get('reason') or 'compaction was not on when this session launched'


_compactions = {}


def latest_compaction(agent_dir):
    """The newest compaction the session has installed: {'install', 'at', 'tokens'} (tokens estimated), or None.

    The estimate is the compaction's own count of the conversation it left
    (`stats.tokens_after`: prompts, summaries and raw leaves at about four
    characters a token, so no system prompt or tools, and well under the real
    count); read again only when the install log changes.
    """
    directory = Path(agent_dir) / 'compaction'
    try:
        log = directory / 'installed.jsonl'
        status = log.stat()
        key = (status.st_mtime_ns, status.st_size)
        cached = _compactions.get(log)
        if cached and cached[0] == key:
            return cached[1]
        record = None
        for line in log.read_text().splitlines():
            try:
                found = json.loads(line)
            except ValueError:
                continue
            if isinstance(found, dict) and re.fullmatch(r'[0-9a-f-]{36}', str(found.get('install', ''))) and found.get('at'):
                record = found
        result = None
        if record:
            # installed.jsonl's `at` is when the record was derived from the transcript, possibly much later;
            # the install file is written just before the rows are handed to the harness.
            payload = json.loads((directory / 'installs' / f"{record['install']}.json").read_text())
            tokens, created = payload.get('stats', {}).get('tokens_after'), payload.get('created_at')
            if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0 and created:
                result = {'install': record['install'], 'at': created, 'tokens': tokens}
        _compactions[log] = (key, result)
        return result
    except (OSError, ValueError, AttributeError):
        return None


def _moment(text):
    try:
        return datetime.fromisoformat(text.replace('Z', '+00:00')) if isinstance(text, str) else None
    except ValueError:
        return None


def _estimate(row):
    """{'tokens', 'window'} between our latest install and the agent's next real response, else None.

    Until a response, core's reading is still the last real request before the
    compaction (the rows an install stores carry no usage), so the dashboard
    would show that stale size. A response newer than the install has the real
    size, and core's own cell shows again.
    """
    try:
        directory = Path(row['universe']) / 'state' / 'agents' / row['id']
    except (KeyError, TypeError):
        return None
    compaction = latest_compaction(directory)
    if compaction is None:
        return None
    usage = row.get('usage') if isinstance(row.get('usage'), dict) else {}
    value = usage.get('value') if usage.get('state') == 'ok' and isinstance(usage.get('value'), dict) else {}
    context = value.get('context') if isinstance(value.get('context'), dict) else {}
    responded, installed = _moment(context.get('responded_at')), _moment(compaction['at'])
    if installed is None or (responded and responded > installed):
        return None
    window = context.get('window')
    window = window if isinstance(window, int) and not isinstance(window, bool) and window > 0 else None
    return {'tokens': compaction['tokens'], 'window': window}


def context_cell(row):
    """The Context column's cell: compaction's estimate ('~22k/200k') after an install, else None (core's cell)."""
    found = _estimate(row)
    if found is None:
        return None
    window = f"/{api.text.tokens(found['window'])}" if found['window'] else ''
    return f"~{api.text.tokens(found['tokens'])}{window}"


def estimate_line(row):
    """The inspector's line on what that estimate is, while it stands in (shown as "compaction: ...")."""
    found = _estimate(row)
    if found is None:
        return None
    return (f"estimated context ~{api.text.tokens(found['tokens'])}: the conversation only, without the system prompt "
            "and tools, until the next response")


def _families(mv, root):
    """{harness name: family} for the harnesses of the universe at `root`."""
    found = {}
    for manifest in sorted((Path(root) / 'harnesses').glob('*/harness.json')):
        try:
            info = mv.harness_info(root, manifest.parent.name)
        except api.Error:
            continue
        found[info.name] = info.family
    return found


def doctor(mv, universe):
    """Why this universe's compaction settings cannot be used, by the file or by a harness that compacts. A setting
    GOAT ignores is not repeated here: mv2 doctor lists the settings check's notes itself (API 1.15)."""
    root = universe.path
    try:
        config.load(root)
    except ValueError as error:
        return [str(error)]
    found = []
    for name, family in _families(mv, root).items():
        settings, problem = state(root, name, family)
        if problem and settings is None:  # a model or effort the harness won't run is a settings note (mv2 lists
            found.append(problem)         # those itself), and none while compaction is off for the harness
    return found


def check_settings(mv, settings, root):
    """plugin-settings/compaction.json: schema 2, every section valid, and each harness's builder settings its own
    checks accept. A key GOAT doesn't know is ignored, but one these settings add (`mv2 plugins settings --set`, which
    checks before writing) is refused, being a typo at the moment of typing. Returns the notes, one per ignored key,
    which mv2 plugins info and settings show (API 1.15; an older core ignores them)."""
    loaded = config.parse(settings, root)
    if loaded.schema != 2:
        raise ValueError('plugin-settings/compaction.json is "schema": 2')
    families, notes = _families(mv, root), []
    for name, family in families.items():
        problem = support.refusal(root, name, family, loaded, notes)  # a model the file already holds is let through
        if problem:
            raise ValueError(problem)
        settings, standing = state(root, name, family, loaded)
        if standing and settings is not None and settings.enabled:  # mv2 shows it in info, settings and doctor
            notes.append(support.standing_note(root, name, standing))
    unknown = support.unknown(loaded, families)
    added = sorted(set(unknown) - set(support.unknown(config.written(support.on_disk(root), root), families)))
    if added:
        raise ValueError(f'compaction has no setting {", ".join(added)} (check its name)')
    # The settings' notes (plugin API 1.15): each ignored key, and a fallback model the harness won't run.
    return [support.unknown_note(path) for path in unknown] + notes


def migrate(data, source):
    """compaction.json (schema 1) as plugin-settings/compaction.json, and whether the plugin is on.

    A harness requiring opt-in stays off. Every other harness the old file names,
    and every harness of the universe being converted that can compact, gets
    `harnesses.<name>.enabled` written out as the old file resolved it (its
    `harnesses.<name>.enabled`, else its top-level `enabled`, off by default).
    The plugin is on where that leaves compaction on for some harness. Everything
    else but `enabled` is kept as it was. A harness added later follows the
    plugin's switch.
    """
    if source != 'legacy':
        raise ValueError(f'no migration from compaction settings version {source}')
    old = config.parse(data, _universe_root())
    families = _universe_harnesses()
    inherited = {name for name, family in families.items() if family not in config.OPT_IN}
    names = sorted({'claude', *old.harnesses, *inherited})
    # A legacy switch predates protected storage. It cannot grant permission to change a Codex file.
    enabled = {name: families.get(name, name) not in config.OPT_IN and old.for_harness(name).enabled
               for name in names}
    on = any(enabled.values())
    settings = {'schema': 2}
    if 'default' in data:
        settings['default'] = data['default']
    sections = data.get('harnesses') or {}
    settings['harnesses'] = {name: {'enabled': enabled[name], **{key: value for key, value in (sections.get(name) or {}).items()
                                                                  if key != 'enabled'}}
                             for name in names}
    return settings, on


def _universe_root():
    """The universe being converted, or None where there is none."""
    try:
        return support.MV.universe().path
    except Exception:
        return None


def _universe_harnesses():
    """The harnesses that can compact in the universe being converted (mv2 sets it as the current one)."""
    try:
        return command._harnesses(support.MV.universe().path)
    except Exception:  # no universe here: the old file's own names still get their switch
        return {}


def register(mv: api.Plugin):
    support.MV = mv  # command, screens and the helper actions reach mv2 through it
    mv.launch.contribute('claude', launch)
    mv.capabilities.add('compaction', lambda info: capability(mv, info))
    # Stands in for core's Context column where compaction is on; core's own cell shows wherever it gives None.
    mv.dashboard.column('context', 'Context', 10, context_cell, replaces='context')
    mv.dashboard.inspector(estimate_line)
    mv.doctor.check(lambda universe: doctor(mv, universe))
    mv.settings.check(lambda settings, root: check_settings(mv, settings, root))
    mv.settings.migrate(migrate)
    mv.updated(support.updated)  # summaries carried over once to how mv2 groups turns now (regroup.py)
    if support.answered():  # the history of an agent whose harness installs a replacement (engine/history.py)
        from .engine import history
        for family in support.answered():
            mv.history.replace(family, history.answer, preflight=partial(history_preflight, family=family))
    mv.cli.command('compaction', command.configure, command.run)
    for name in ACTIONS:
        mv.helper.action(name, lambda arguments, name=name: actions.main([name, *arguments]))
    # Its settings under the dashboard's P screen: its own screen, which also opens each agent's scheduler.
    mv.dashboard.settings(screen='screens:CompactionScreen')
