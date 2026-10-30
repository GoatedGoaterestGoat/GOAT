"""The harnesses tree compaction supports: each family's compaction source, its builder settings, and agents.

A source implements engine.protocol.CompactionSource for one harness family;
SOURCES maps the family to its module and class. Everything else in the plugin
reaches a harness through here. The sources are imported here, at module level:
a process that reloads the plugin (mv2's loader.reset) then never mixes one
copy's engine with another copy's source.
"""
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


def state(root, harness, family, loaded=None):
    """(settings, None) for a harness in the universe at `root`, or (None, why its settings cannot be used).

    `loaded` checks parsed settings (config.Config) before they are written
    instead of the file on disk. A family without a compaction source gives
    (None, None). Launches, capabilities and `mv2 doctor` use it; `mv2
    compaction` refuses loudly instead.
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
    try:
        check(settings.builder, _harness(root, harness))
    except ValueError as error:
        return None, f'{config.path(root)}: harnesses.{harness}.builder: {error}'
    return settings, None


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
