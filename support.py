"""The harnesses tree compaction supports: each family's compaction source, its builder settings, and agents.

A source implements engine.protocol.CompactionSource for one harness family;
SOURCES maps the family to its module and class. Everything else in the plugin
reaches a harness through here. The sources are imported here, at module level:
a process that reloads the plugin (mv2's loader.reset) then never mixes one
copy's engine with another copy's source.
"""
import json
from pathlib import Path

from multiverse.plugins import api
from .engine import config, pipeline
from .sources import claude

# The api.Plugin that register() received; set before anything calls into the plugin.
MV = None

# Each harness family with a compaction source: its module (in sources/) and the class.
SOURCES = {'claude': (claude, 'ClaudeCompaction')}


def _module(family):
    return SOURCES.get(family, (None, None))


def builder_support(family):
    """(builder defaults, check_builder) of a harness family's compaction source, or None without one."""
    module, _ = _module(family)
    if module is None:
        return None
    return dict(module.BUILDER_DEFAULTS), module.check_builder


def _harness(root, name):
    """The universe's api.Harness that checks a builder's models, or None where it can't be had."""
    try:
        return MV.universe(root).harness(name) if MV is not None else None
    except api.Error:
        return None


def unknown(loaded, families) -> list[str]:
    """The dotted path of every setting GOAT doesn't know and ignores: the file's own (Config.unknown) and, for each
    harness with a compaction source ({name: family}), the builder options that source doesn't have."""
    paths = list(loaded.unknown)
    for name in sorted(families):
        support = builder_support(families[name])
        if support is not None:
            paths += [f'harnesses.{name}.builder.{key}' for key in loaded.unknown_options(name, support[0])]
    return paths


def unknown_note(path) -> str:
    """How one is named where the file is known (the settings' notes in mv2 plugins info and settings)."""
    return f"unknown setting {path}: ignored (a typo, or a newer GOAT's setting?)"


def unknown_lines(root, paths) -> list[str]:
    """How mv2 doctor and the settings screen name them: the file, then the note."""
    return [f'{config.path(root)}: {unknown_note(path)}' for path in paths]


def state(root, harness, family, loaded=None, notes=None):
    """(settings, None) for a harness in the universe at `root`; (None, why) when the file can't be used for it; or
    (settings, why) when the file is fine but the harness won't run its builder's model or effort now (a model the
    harness doesn't allow, an effort the model doesn't take, as after harness.json's models changed). Compaction stays
    on there: each compaction fails with `why` until it is fixed, and the harness's own compaction never runs in its
    place.

    `loaded` checks parsed settings (config.Config) before they are written
    instead of the file on disk. `notes` collects what the harness won't run
    but compaction doesn't need (a fallback model). A family without a
    compaction source gives (None, None). Launches, capabilities and `mv2
    doctor` use it; `mv2 compaction` refuses loudly instead.
    """
    support = builder_support(family)
    if support is None:
        return None, None
    defaults, check = support
    try:
        loaded = loaded or config.load(root)
        settings = loaded.for_harness(harness, defaults)
    except ValueError as error:
        return None, str(error)
    # A field this harness stores under its own name (Claude's claude_max_retries) is refused under the neutral one:
    # a GOAT before 469dd94 refuses that name, so a file holding it would turn compaction off after a downgrade.
    written = (loaded.harnesses.get(harness) or {}).get('builder') or {}
    for name, field in config.RENAMED.items():
        if name in defaults and field in written:
            return None, (f'{config.path(root)}: harnesses.{harness}.builder: {field}: this harness stores it as {name} '
                          '(an older GOAT reads only that name)')
    where = f'{config.path(root)}: harnesses.{harness}.builder'
    try:
        check(settings.builder)  # what the file alone says
    except ValueError as error:
        return None, f'{where}: {error}'
    found = []
    try:
        check(settings.builder, _harness(root, harness), found)
    except ValueError as error:
        return settings, f'{where}: {error}'
    if notes is not None:
        notes.extend(relative(root, f'harnesses.{harness}.builder: {note}') for note in found)
    return settings, None


def relative(root, text) -> str:
    """`text` with the universe's own paths written from it (harnesses/claude/harness.json): a settings note is cut
    at 200 characters, and an absolute path would take most of them."""
    for prefix in {f'{root}/', f'{Path(root).resolve()}/'}:
        text = text.replace(prefix, '')
    return text


def standing_note(root, harness, problem) -> str:
    """The settings note for a model or effort the harness won't run while compaction is on for it: what happens
    first, then mv2's reason, so the cut at 200 characters leaves the part that matters."""
    reason = problem.split(f'harnesses.{harness}.builder: ', 1)[-1]
    return relative(root, f'harnesses.{harness}.builder: compactions fail until this is fixed: {reason}')


def on_disk(root):
    """The settings the universe has now, which new settings are judged against: its file as written, or the
    defaults without one (an unreadable file holds no key to keep)."""
    file = config.path(root)
    try:
        return json.loads((file if file.exists() else Path(__file__).parent / 'defaults' / 'settings.json').read_text())
    except (OSError, ValueError):
        return {}


def refusal(root, harness, family, loaded, notes=None):
    """Why settings about to be written (`loaded`) must be refused for a harness, or None. A model or effort the
    harness won't run is refused only when this write changes the builder: when the file already holds it (the
    harness's models changed under it), refusing would keep every other setting from being changed, and to mv2 a
    settings check that refuses the file on disk leaves the plugin out of launches, guard and all, so Claude would
    compact on its own."""
    settings, problem = state(root, harness, family, loaded, notes)
    if not problem or settings is None:
        return problem
    try:
        current = config.parse(on_disk(root)).for_harness(harness, builder_support(family)[0]).builder
    except ValueError:
        return problem
    return problem if current != settings.builder else None


def source(harness, session, agent=None):
    """The compaction source for this exact session (api.HarnessInfo, api.SessionInfo, and the api.Agent that
    reads its transcript), or CompactionError."""
    module, name = _module(harness.family)
    if module is None:
        raise pipeline.CompactionError(f'The {session.harness} harness does not support compaction')
    return getattr(module, name)(harness, session, agent)


# How each harness family with a compaction source is named to a person.
FAMILY_NAMES = {'claude': 'Claude'}


def unsupported(name, harness) -> str:
    """Why an agent of a harness without a compaction source cannot use tree compaction: an answer, not a failure."""
    families = ' and '.join(FAMILY_NAMES.get(family, family) for family in sorted(SOURCES))
    return f'{name} runs the {harness} harness, which does not support compaction: tree compaction works only for {families} agents'


def open_agent(root, reference):
    """An agent's compaction context (pipeline.Agent), found by name, ID or directory name.

    ValueError (shown as a plain `mv2: ...`) for an agent of a harness with no compaction source."""
    agent = MV.universe(root).agent(reference)
    # The home its launches use (API 1.12): a dashboard or the host may not share the agent's environment.
    harness = MV.harness_info(agent.universe.path, agent.harness, agent=agent)
    if _module(harness.family)[0] is None:
        raise ValueError(unsupported(agent.name, agent.harness))
    session = agent.session()
    return pipeline.open_agent(agent.universe.path, agent.directory, agent.harness, source(harness, session, agent))
