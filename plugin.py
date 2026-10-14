"""Tree compaction as a bundled plugin (docs/plugins.md, "Moving compaction into a plugin").

The plugin's own code: engine/ (harness-neutral: settings, schedulers, trees,
building, compaction, the helper actions), sources/ (each harness family's
compaction source), support.py (which harnesses it supports), command.py
(`mv2 compaction`), screens.py (its settings under the dashboard's P) and
claude/ (its Claude plugin, which answers /compact). register() wires them to
mv2 and keeps the API object in support.MV; nothing here imports mv2 beyond
multiverse.plugins.api and multiverse.plugins.ui. Until a universe is migrated, its compaction.json (the manifest's
settings.legacy) keeps the plugin on there.
"""
from datetime import datetime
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
# subagent's own compaction is never blocked by a plugin that cannot load.
GUARD = '"${MV2_PYTHON:-python3}" -m multiverse.plugins run compaction guard; [ $? = 2 ] && exit 2; exit 0'
# The helper actions harness integrations run (`python -m multiverse.plugins run compaction ACTION`).
ACTIONS = ('install', 'background', 'status', 'worker', 'guard')


def launch(info):
    """A bridged Claude launch: the mod's switch and the guard while compaction is on, or why it is not.

    An unusable compaction.json never stops a launch: it runs without
    compaction, without the guard, and says why. A plain launch has no mod.
    """
    if info.universe is None or not info.bridge:
        return None
    settings, problem = state(info.universe, info.harness, info.family)
    if problem:
        _clear_item(info)
        return api.Contribution(problem=f'Launched without compaction: {problem}', mode='without compaction')
    if settings is None or not settings.enabled:
        _clear_item(info)
        return None
    # MV2_COMPACTION_PLUGIN: this launch loads the plugin's own Claude directory (claude/), so the
    # multiverse mod's transition copy of the hooks stands aside.
    return api.Contribution(environment={'MV2_COMPACTION': '1', 'MV2_COMPACTION_PLUGIN': '1'},
                            claude_settings={'hooks': {'PreCompact': [{'hooks': [{'type': 'command', 'command': GUARD}]}]}})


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
    if not mv.harness_info(info.universe, info.harness).bridge:
        return api.Capability('unavailable', 'Needs the multiverse mod: remove "inbox_bridge": false from harness.json')
    settings, problem = state(info.universe, info.harness, info.family)
    if problem:
        return api.Capability('error', f'{problem}; launches run without compaction')
    if not settings.enabled:
        return api.Capability('unavailable', f'Off for {info.harness} in {config.path(info.universe).relative_to(info.universe)}')
    if info.state == 'running':
        why = _not_in_launch(info)
        if why:
            return api.Capability('error', f'{why}; restart the agent to use compaction')
    return api.Capability('supported', mechanism='claude-mod-session-compact')


def _not_in_launch(info):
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
    if 'claude_settings' in (mine.get('added') or []):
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


def usage(info, value):
    """After our compaction, its own count of the conversation stands in for the context until a response comes.

    The harness's `context.responded_at` says when its latest main-thread
    response came; a response newer than the compaction has the real size.
    """
    compaction = latest_compaction(info.directory)
    if compaction is None:
        return None
    context = value.get('context') if isinstance(value.get('context'), dict) else {}
    responded, installed = _moment(context.get('responded_at')), _moment(compaction['at'])
    if installed is None or (responded and responded > installed):
        return None
    context = {key: item for key, item in context.items() if key not in ('tokens', 'percent')}
    context.update(tokens=compaction['tokens'], estimated=True, estimated_reason='after compaction: conversation only',
                   estimated_at=compaction['at'], estimated_from=compaction['install'])
    return {**value, 'context': context}


def doctor(mv, universe):
    """Why this universe's compaction.json cannot be used, by the file or by a harness that compacts."""
    root = universe.path
    try:
        config.load(root)
    except ValueError as error:
        return [str(error)]
    found = []
    for manifest in sorted((root / 'harnesses').glob('*/harness.json')):
        try:
            info = mv.harness_info(root, manifest.parent.name)
        except api.Error:
            continue
        problem = state(root, info.name, info.family)[1]
        if problem:
            found.append(problem)
    return found


def check_settings(mv, settings, root):
    """plugin-settings/compaction.json: schema 2, every section valid, and each harness's builder settings its own checks accept."""
    loaded = config.parse(settings)
    if loaded.schema != 2:
        raise ValueError('plugin-settings/compaction.json is "schema": 2')
    for manifest in sorted((Path(root) / 'harnesses').glob('*/harness.json')):
        try:
            info = mv.harness_info(root, manifest.parent.name)
        except api.Error:
            continue
        problem = state(root, info.name, info.family, loaded)[1]
        if problem:
            raise ValueError(problem)


def migrate(data, source):
    """compaction.json (schema 1) as plugin-settings/compaction.json, and whether the plugin is on.

    Converting never turns a harness on or off. Every harness the old file names,
    and every harness of the universe being converted that can compact, gets
    `harnesses.<name>.enabled` written out as the old file resolved it (its
    `harnesses.<name>.enabled`, else its top-level `enabled`, off by default).
    The plugin is on where that leaves compaction on for some harness. Everything
    else but `enabled` is kept as it was. A harness added later follows the
    plugin's switch.
    """
    if source != 'legacy':
        raise ValueError(f'no migration from compaction settings version {source}')
    old = config.parse(data)
    names = sorted({'claude', *old.harnesses, *_universe_harnesses()})
    enabled = {name: old.for_harness(name).enabled for name in names}
    on = any(enabled.values())
    settings = {'schema': 2}
    if 'default' in data:
        settings['default'] = data['default']
    sections = data.get('harnesses') or {}
    settings['harnesses'] = {name: {'enabled': enabled[name], **{key: value for key, value in (sections.get(name) or {}).items()
                                                                  if key != 'enabled'}}
                             for name in names}
    return settings, on


def _universe_harnesses():
    """The harnesses that can compact in the universe being converted (mv2 sets it as the current one)."""
    try:
        return list(command._harnesses(support.MV.universe().path))
    except Exception:  # no universe here: the old file's own names still get their switch
        return []


def register(mv: api.Plugin):
    support.MV = mv  # command, screens and the helper actions reach mv2 through it
    mv.launch.contribute('claude', launch)
    mv.capabilities.add('compaction', lambda info: capability(mv, info))
    mv.usage.adjust(usage)
    mv.doctor.check(lambda universe: doctor(mv, universe))
    mv.settings.check(lambda settings, root: check_settings(mv, settings, root))
    mv.settings.migrate(migrate)
    mv.cli.command('compaction', command.configure, command.run)
    for name in ACTIONS:
        mv.helper.action(name, lambda arguments, name=name: actions.main([name, *arguments]))
    # Its settings under the dashboard's P screen: its own screen, which also opens each agent's scheduler.
    mv.dashboard.settings(screen='screens:CompactionScreen')
