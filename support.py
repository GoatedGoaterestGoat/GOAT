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
from .sources import claude, codex

# The api.Plugin that register() received; set before anything calls into the plugin.
MV = None

# Each harness family with a compaction source: its module (in sources/) and the class.
SOURCES = {'claude': (claude, 'ClaudeCompaction'), 'codex': (codex, 'CodexCompaction')}


def _family(root, name):
    """A harness's family, for the settings (config.FAMILY): an opt-in family's harness under another name too."""
    if MV is None:
        return None
    try:
        return getattr(MV.universe(root).harness(name).info, 'family', None)
    except api.Error:
        return None


config.OPT_IN.update(family for family, (module, _) in SOURCES.items() if getattr(module, 'OPT_IN', False))
config.SECTION_OPTIONS.update({family: dict(module.SECTION_OPTIONS) for family, (module, _) in SOURCES.items()
                               if getattr(module, 'SECTION_OPTIONS', None)})
config.FAMILY = _family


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


def state(root, harness, family, loaded=None, notes=None, *, require_catalog=False):
    """(settings, None) for a harness in the universe at `root`; (None, why) when the file can't be used for it; or
    (settings, why) when the file is fine but the harness won't run its builder's model or effort now (a model the
    harness doesn't allow, an effort the model doesn't take, as after harness.json's models changed). Compaction stays
    on there: until it is fixed no agent starts with it, a running agent's compactions fail with `why`, and the harness's
    own compaction never runs in its place.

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
    if not settings.enabled and not defaults.get('model'):  # off, and no default of its own: nothing to check yet
        return settings, None
    if not settings.builder.model:  # a source with no default model: the person chooses one
        return None, f'{where}: model: choose the model that builds trees for this harness (it has no default)'
    try:
        check(settings.builder)  # what the file alone says
    except ValueError as error:
        return None, f'{where}: {error}'
    found = []
    try:
        target = _harness(root, harness)
        if require_catalog and target is None:
            raise ValueError(f'cannot check the builder for {harness}')
        check(settings.builder, target, found)
    except (api.AccessDenied, api.ModelsUnavailable) as error:
        # Settings can be saved while the plugin is off. Launch and dispatch must prove the builder.
        if require_catalog:
            return settings, f'{where}: cannot check the builder for {harness}: {error}'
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
    return relative(root, f'harnesses.{harness}.builder: agents won\'t start and compactions fail: {reason}')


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
    harness's models changed under it), refusing would keep every other setting from being changed, among them the
    one that turns compaction off for the harness."""
    settings, problem = state(root, harness, family, loaded, notes)
    if not problem or settings is None:
        return problem
    try:
        current = config.parse(on_disk(root), root).for_harness(harness, builder_support(family)[0]).builder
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
FAMILY_NAMES = {'claude': 'Claude', 'codex': 'Codex'}


def unsupported(name, harness) -> str:
    """Why an agent of a harness without a compaction source cannot use tree compaction: an answer, not a failure."""
    families = ' and '.join(FAMILY_NAMES.get(family, family) for family in sorted(SOURCES))
    return f'{name} runs the {harness} harness, which does not support compaction: tree compaction works only for {families} agents'


def _named(universe, ident) -> str:
    """An agent's name for a message, with its ID if the name can't be read."""
    try:
        return MV.universe(universe).agent(ident).name
    except Exception:
        return ident


def open_agent(root, reference):
    """An agent's compaction context (pipeline.Agent), found by name, ID or directory name.

    ValueError (shown as a plain `mv2: ...`) for an agent of a harness with no compaction source, and
    config.Unusable (a ValueError too) for builder settings its harness won't run."""
    agent, found = _agent_source(root, reference)
    return pipeline.open_agent(agent.universe.path, agent.directory, agent.harness, found)


class NoSource(ValueError):
    """The agent's harness has no compaction source: nothing of GOAT's to do for it."""


REWRITE = 'rewrite'  # the access level replacing an agent's history needs (plugin API 1.30)


def short_of_rewrite(root) -> str | None:
    """Why GOAT may not replace an agent's history in universe `root`: it is on here below the rewrite level (a person
    recorded a lower grant, or a ceiling holds it), in words naming the fix; None at rewrite, or where it is off (the
    off paths say that) or the level can't be read (the install, and mv2's dispatcher, judge it then)."""
    try:
        level = MV.access(root) if MV is not None else None
    except Exception:
        return None
    if level is None or level == REWRITE:
        return None
    return (f"compaction can't replace this session's history here: it has {level} access and needs rewrite; "
            'run mv2 plugins grant compaction rewrite')


def answered() -> list[str]:
    """The harness families whose source reads mv2's normalized transcript: GOAT answers mv2's request for their
    agents' history (engine/history.py)."""
    from .sources.normalized import NormalizedCompaction
    return sorted(family for family, (module, name) in SOURCES.items()
                  if isinstance(getattr(module, name, None), type) and issubclass(getattr(module, name), NormalizedCompaction))


def open_request(request):
    """The compaction context (pipeline.Agent) for mv2's history request: its source reads at the request's tip
    and generation, and no model run outlives its deadline; NoSource for a harness without a normalized source."""
    agent = request.agent
    harness = MV.harness_info(agent.universe.path, agent.harness, agent=agent)
    if harness.family not in answered():
        raise NoSource(unsupported(agent.name, agent.harness))
    module, name = _module(harness.family)
    found = getattr(module, name)(harness, agent.session(), agent, tip=request.tip, generation=request.generation)
    found.deadline = request.deadline
    return pipeline.open_agent(agent.universe.path, agent.directory, agent.harness, found)


def _agent_source(root, reference):
    """The agent (api.Agent) and its session's compaction source, its builder settings unchecked; NoSource for an
    agent of a harness with no compaction source."""
    agent = MV.universe(root).agent(reference)
    # The home its launches use (API 1.12): a dashboard or the host may not share the agent's environment.
    harness = MV.harness_info(agent.universe.path, agent.harness, agent=agent)
    if _module(harness.family)[0] is None:
        raise NoSource(unsupported(agent.name, agent.harness))
    return agent, source(harness, agent.session(), agent)


def _needs_regroup(universe, store):
    """Normalized sources started after the grouping change. Their trees never need the legacy conversion."""
    from .engine import regroup
    if store.gone or regroup.done(store) or not (store.summaries.exists() or store.trees.exists()):
        return False
    try:
        agent = MV.universe(universe).agent(store.directory.parent.name)
        return _family(universe, agent.harness) not in answered()
    except api.Error:
        return True  # Keep a failed lookup visible to the update step.


def updated(universe, deadline):
    """mv2 update's step (API 1.28): carry each agent's summaries over to how mv2 groups turns now, once (regroup.py),
    as far as `deadline` (a time.monotonic() value) allows. An agent with nothing to carry over (converted already, no
    GOAT data, a harness with no compaction source) is passed by. Every other one it doesn't convert is named, with
    why: one it leaves (being built or compacted, or carried over by another process, never waited on; or the time
    was up) and one it can't open or convert (logged in its build.log), and the next agent is still tried. It raises
    once for them all at the end, so mv2 says so in one line, doctor names the step until each converts the next time
    GOAT reads its turns, and the update goes on. No skip is silent. When it only left agents, that is no failure:
    it raises api.UpdateLater (1.29), which mv2 shows as a note; an mv2 without it gets the RuntimeError as before."""
    import time
    from pathlib import Path
    from .engine import regroup
    from .engine.store import Store
    failed, left = [], []
    for directory in sorted(Path(universe, 'state', 'agents').glob('*/compaction')):
        ident = directory.parent.name
        try:
            store = Store(directory.parent)
            if not _needs_regroup(universe, store):
                continue
            if time.monotonic() > deadline - 5:  # each one still to do is named, not started
                left.append((ident, "the update's time was up"))
                continue
            if store.worker_holder() or store.install_holder():
                left.append((ident, 'it was being built or compacted'))
                continue
            try:
                # No builder check: carrying over uses no model, so builder settings the harness won't run yet (a
                # model list from before mv2 knew the model) stop its launches until fixed, never this.
                _, found = _agent_source(universe, ident)
            except NoSource:  # nothing of GOAT's to carry over; any other refusal is this agent's failure, below
                continue
            found.regroup_wait = False
            found.turns(patient=False)  # converts it, unless another process is
            if not regroup.done(store):
                left.append((ident, 'another process was carrying it over'))
        except Exception as error:  # this agent's; the next is still tried
            failed.append(_named(universe, ident))
            try:
                Store(directory.parent).log(f'carrying the summaries over during mv2 update failed: '
                                            f'{type(error).__name__}: {error}')
            except Exception:
                pass
    said = []
    if failed:
        said.append(f"could not carry over the summaries of {', '.join(failed)} (each one's build.log says why)")
    if left:
        said.append('left ' + ', '.join(f'{_named(universe, ident)} ({why})' for ident, why in left))
    later = getattr(api, 'UpdateLater', None)
    if left and not failed and later is not None:  # mv2 adds that each is finished at its next use
        raise later('; '.join(said))
    if said:
        raise RuntimeError('; '.join(said) + '; each is carried over the next time GOAT reads its turns, or with '
                           'mv2 plugins migrate --apply')


def settled(universe) -> bool:
    """Once every agent here with GOAT data is converted (regroup.py), tell mv2 its update step's work is done (API
    1.28), so mv2 doctor stops naming a step an update left unfinished. Called after a conversion at first use."""
    from pathlib import Path
    from .engine.store import Store
    for directory in Path(universe, 'state', 'agents').glob('*/compaction'):
        store = Store(directory.parent)
        if _needs_regroup(universe, store):
            return False
    done = getattr(MV, 'update_done', None)
    if done is not None:
        try:
            done(universe)
        except Exception:  # its record can't be written: mv2 doctor keeps naming the step, nothing worse
            return False
    return True
