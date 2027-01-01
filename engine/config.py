"""Compaction settings: the universe's settings file and each agent's own scheduler.

Compaction is the `compaction` plugin: `plugins.json` turns it on or off for a
universe or subverse, and `plugin-settings/compaction.json` configures it:

    {"schema": 2,
     "default": {"scheduler": "last_k_raw", "k": 2, "budget": 0, "image_mode": "budget_fit"},
     "harnesses": {
       "claude": {
         "builder": {"model": "sonnet", "fallback_model": null, "effort": "medium",
                     "claude_max_retries": 3,
                     "background": true, "concurrency": 1, "turn_retries": 3,
                     "rate_limit": {"retries": 10, "wait_seconds": {"first": 20, "multiplier": 2, "max": 300}}}}}}

While the plugin is on it applies to every harness that supports it;
`harnesses.<name>.enabled: false` turns one harness off. The `default`
scheduler is shared by every harness, and `harnesses.<name>.default` may
replace it. Tree building belongs to one harness, so `builder` exists only
under `harnesses.<name>`: its model, fallback model and effort name that
harness's own, `transport_retries` is how often its run retries a failed
request itself before ours (Claude's settings store it as `claude_max_retries`,
which a GOAT before 469dd94 also reads; a harness that stores it under its own
name refuses the neutral one, see support.state), and any field not listed
above is an option of that harness. The harness supplies their defaults and checks them
(CompactionSource.builder_defaults and check_builder); the other fields mean
the same for every harness. Every field is optional, and a
missing file means the defaults.

A universe's pre-plugin `compaction.json` (schema 1) is never read here: mv2
converts it (on first use, or with `mv2 plugins migrate --apply`, through
plugin.migrate), and until then compaction fails closed in that universe
(NotConverted).

An agent may have its own scheduler in `state/agents/<id>/compaction/config.json`;
without one it follows its harness's default as it is now.
"""
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import re

from multiverse.plugins.api import files

SETTINGS = 'plugin-settings/compaction.json'  # the plugin's settings (schema 2)
# The pre-plugin file (schema 1). mv2 converts it to SETTINGS (`mv2 plugins migrate`, and on first use);
# this plugin reads it only through that conversion (plugin.migrate).
LEGACY = 'compaction.json'
NOT_CONVERTED = f'{LEGACY} has not been converted: run mv2 plugins migrate'
# Each scheduler and the parameters it takes besides `budget`.
SCHEDULERS = {'last_k_raw': ('k',), 'proportional': (), 'uniform': (), 'recency_boosted': ('recency_ratio', 'recency_half_life')}
IMAGE_MODES = ('budget_fit', 'keep_all', 'drop_all')
SHARED = ('enabled', 'default')
SECTION = ('enabled', 'default', 'builder')
# Builder fields every harness understands; any other field is the harness's own option.
BUILDER = ('model', 'fallback_model', 'effort', 'transport_retries', 'background', 'concurrency', 'turn_retries',
           'rate_limit')
# Builder fields stored under another name, read as theirs: {stored name: field}. Claude's settings keep
# claude_max_retries, which a GOAT before 469dd94 also reads, so a downgrade keeps compaction on.
RENAMED = {'claude_max_retries': 'transport_retries'}

# The harness families whose compaction source is turned on only by their own harnesses.<name>.enabled: true, never by
# the plugin being on (support.py fills it from each source's OPT_IN): a source added later then starts refusing no
# launch in a universe that uses GOAT today. FAMILY(root, name) is a harness's family, set by support.py; without it,
# or without a universe to ask, the name is taken as the family.
OPT_IN: set = set()
FAMILY = None
# The settings a family's source adds to its harness sections, beside enabled, default and builder: {family: {key:
# (check, default)}}, where check(value, where) returns the value or raises ValueError. support.py fills it from each
# source's SECTION_OPTIONS; a key is known only in a section of a harness of that family.
SECTION_OPTIONS: dict = {}


def _options_for(root, name) -> dict:
    """The added settings of harness `name`'s family (SECTION_OPTIONS), found through the universe at `root`."""
    family = name
    if FAMILY is not None and root is not None:
        try:
            family = FAMILY(root, name) or name
        except Exception:
            family = name
    return SECTION_OPTIONS.get(family, {})
SCHEDULE = ('scheduler', 'budget', 'k', 'recency_ratio', 'recency_half_life', 'image_mode')
RATE_LIMIT, WAIT_SECONDS = ('retries', 'wait_seconds'), ('first', 'multiplier', 'max')


@dataclass(frozen=True)
class Schedule:
    """How a budget is shared across turns, as Multiverse v1 shares it.

    `budget` covers the whole compacted conversation. Prompt text is always
    kept and comes off the top; prompt images are kept as `image_mode` says
    (`budget_fit`: newest first while they fit half of what is left,
    `keep_all`, or `drop_all`); the scheduler shares the rest among the turns'
    assistant content. `last_k_raw` keeps the last `k` turns whole and shares
    what is left among the earlier ones.
    """
    scheduler: str = 'last_k_raw'
    budget: int = 0
    k: int = 2
    recency_ratio: float = 3.0
    recency_half_life: float = 10.0
    image_mode: str = 'budget_fit'

    def settings(self):
        """Only the fields this scheduler uses, as they are written in a file."""
        values = {'scheduler': self.scheduler, 'budget': self.budget}
        values.update({name: getattr(self, name) for name in SCHEDULERS[self.scheduler]})
        if self.image_mode != 'budget_fit':
            values['image_mode'] = self.image_mode
        return values


@dataclass(frozen=True)
class RateLimit:
    """Waits between retries of one merge call that was rate limited or overloaded."""
    retries: int = 10
    first: float = 20.0
    multiplier: float = 2.0
    maximum: float = 300.0

    def wait(self, attempt: int, retry_after: float | None = None) -> float:
        """Seconds to wait before retry number `attempt` (1-based)."""
        delay = min(self.first * self.multiplier ** (attempt - 1), self.maximum)
        return min(max(delay, retry_after or 0.0), self.maximum)


@dataclass(frozen=True)
class Builder:
    """One harness's tree building.

    `model`, `fallback_model` (takes over a turn that `model` still refuses
    after its retries; None fails the turn instead) and `effort` name that
    harness's own; `options` are its other settings, as written. The harness
    supplies their defaults and checks them. `fallback_named`: the settings name
    the fallback model, so it is not the harness's default (null or no setting:
    the default; false: none). Only a named one the harness won't run is noted.
    """
    model: str | None = None
    fallback_model: str | None = None
    fallback_named: bool = False
    effort: str | None = None
    transport_retries: int | None = None
    options: dict = field(default_factory=dict)
    background: bool = True
    concurrency: int = 1
    turn_retries: int = 3
    rate_limit: RateLimit = field(default_factory=RateLimit)


@dataclass(frozen=True)
class Settings:
    """What one harness's sessions use; `options` are the settings its family's source adds (SECTION_OPTIONS),
    each its written value or its default."""
    enabled: bool = False
    default: Schedule = field(default_factory=Schedule)
    builder: Builder = field(default_factory=Builder)
    options: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Config:
    """The whole file: shared settings and each harness's own, as written."""
    shared: dict = field(default_factory=dict)
    harnesses: dict = field(default_factory=dict)
    schema: int = 1
    # Dotted paths of the keys GOAT doesn't know, set aside: a file a newer GOAT wrote keeps an older one working, and
    # mv2 doctor and the settings screen name them, so a typo stays visible (the user's rule, 2026-10-30).
    unknown: tuple = ()
    root: object = None  # the universe the settings were loaded from, None for parsed ones

    def for_harness(self, name: str, defaults: dict | None = None) -> Settings:
        """One harness's settings; `defaults` are its builder defaults (CompactionSource.builder_defaults), whose
        own options are the only ones it takes: any other builder option is set aside (unknown_options)."""
        override = self.harnesses.get(name, {})
        merged = {**self.shared, **{key: override[key] for key in SHARED if key in override}}
        own = _renamed(override.get('builder', {}))
        named = isinstance(own, dict) and isinstance(own.get('fallback_model'), str) and own['fallback_model'] != 'false'
        if isinstance(own, dict) and 'fallback_model' in own and own['fallback_model'] is None:
            # null is the harness's default fallback: GOAT's own defaults file writes it into every universe that
            # turned compaction on, so it can't mean "none" (the user's choice, 2026-12-06); false means none.
            own = {key: value for key, value in own.items() if key != 'fallback_model'}
        merged['builder'] = _merge(_renamed(defaults or {}), own)
        if defaults is not None and isinstance(merged['builder'], dict):
            unknown = set(self.unknown_options(name, defaults))
            merged['builder'] = {key: value for key, value in merged['builder'].items() if key not in unknown}
        settings = _settings(merged, f'harnesses.{name}' if name in self.harnesses else 'compaction settings')
        if name and override.get('enabled') is not True and self.family(name) in OPT_IN:
            settings = replace(settings, enabled=False)  # on only where its own section turns it on
        declared = _options_for(self.root, name) if name else {}
        if declared:
            where = f'harnesses.{name}'
            settings = replace(settings, options={key: (check(override[key], f'{where}: {key}') if key in override
                                                        else default) for key, (check, default) in declared.items()})
        return replace(settings, builder=replace(settings.builder, fallback_named=named))

    def family(self, name: str) -> str:
        """Harness `name`'s family, or the name itself where it can't be had."""
        if FAMILY is None or self.root is None:
            return name
        try:
            return FAMILY(self.root, name) or name
        except Exception:
            return name

    def unknown_options(self, name: str, defaults: dict) -> list[str]:
        """The builder options harness `name` has written that its source doesn't have (none of its defaults)."""
        builder = _renamed((self.harnesses.get(name) or {}).get('builder') or {})
        own = {key for key in _renamed(defaults) if key not in BUILDER}
        return sorted(key for key in builder if key not in BUILDER and key not in own) if isinstance(builder, dict) else []


def _renamed(builder):
    """A builder section with fields an earlier GOAT named otherwise under their names now (RENAMED); a field
    written under both keeps the new name's value."""
    if not isinstance(builder, dict):
        return builder
    result = {key: value for key, value in builder.items() if key not in RENAMED}
    for old, new in RENAMED.items():
        if old in builder:
            result.setdefault(new, builder[old])
    return result


def _merge(base, override):
    result = dict(base)
    for key, value in override.items():
        result[key] = _merge(base[key], value) if isinstance(value, dict) and isinstance(base.get(key), dict) else value
    return result


def _set_aside(value, root=None):
    """The settings without the keys GOAT doesn't know, and those keys' dotted paths (Config.unknown). Known keys
    with bad values are still refused by parse; builder options are each harness's own (Config.for_harness)."""
    unknown = []

    def keep(item, allowed, where):
        if not isinstance(item, dict):
            return item  # refused by parse, as before
        unknown.extend(where + str(key) for key in item if key not in allowed)
        return {key: entry for key, entry in item.items() if key in allowed}

    top = keep(value, ('schema', *SHARED, 'harnesses'), '')
    if 'default' in top:
        top['default'] = keep(top['default'], SCHEDULE, 'default.')
    if isinstance(top.get('harnesses'), dict):
        harnesses = {}
        for name, override in top['harnesses'].items():
            where = f'harnesses.{name}.'
            override = keep(override, (*SECTION, *_options_for(root, name)), where)
            if isinstance(override, dict) and 'default' in override:
                override['default'] = keep(override['default'], SCHEDULE, where + 'default.')
            builder = override.get('builder') if isinstance(override, dict) else None
            if isinstance(builder, dict) and isinstance(builder.get('rate_limit'), dict):
                limits = keep(builder['rate_limit'], RATE_LIMIT, where + 'builder.rate_limit.')
                if 'wait_seconds' in limits:
                    limits['wait_seconds'] = keep(limits['wait_seconds'], WAIT_SECONDS,
                                                  where + 'builder.rate_limit.wait_seconds.')
                override['builder'] = {**builder, 'rate_limit': limits}
            harnesses[name] = override
        top['harnesses'] = harnesses
    return top, unknown


def written(value, root=None) -> Config:
    """Which keys the settings hold, their values unchecked: what unknown keys they have, also in a file whose other
    values parse would refuse. `root` is the universe they are for, as for parse."""
    if not isinstance(value, dict):
        return Config()
    kept, unknown = _set_aside(value, root)
    harnesses = kept.get('harnesses') if isinstance(kept.get('harnesses'), dict) else {}
    return Config({}, {name: item for name, item in harnesses.items() if isinstance(item, dict)}, 1, tuple(unknown))


def _fields(value, allowed, where):
    if not isinstance(value, dict):
        raise ValueError(f'{where} must be an object')
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f'Unknown {where} fields: {sorted(unknown)}')
    return value


def _integer(value, where, low=0, high=None):
    if isinstance(value, bool) or not isinstance(value, int) or value < low or (high is not None and value > high):
        bound = f'from {low} to {high}' if high is not None else f'of at least {low}'
        raise ValueError(f'{where} must be a whole number {bound}')
    return value


def _number(value, where, low=0.0, strict=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < low or (strict and value == low):
        raise ValueError(f'{where} must be a number {"above" if strict else "of at least"} {low:g}')
    return float(value)


def parse_schedule(value, where='scheduler settings') -> Schedule:
    value = _fields(value, SCHEDULE, where)
    name = value.get('scheduler', 'last_k_raw')
    if name not in SCHEDULERS:
        raise ValueError(f'Unknown scheduler {name!r}; choose one of {", ".join(SCHEDULERS)}')
    extra = set(value) - {'scheduler', 'budget', 'image_mode', *SCHEDULERS[name]}
    if extra:
        raise ValueError(f'{name} does not take {", ".join(sorted(extra))}')
    schedule = Schedule(name, _integer(value.get('budget', 0), 'budget'))
    if 'k' in value:
        schedule = replace(schedule, k=_integer(value['k'], 'k'))
    if 'recency_ratio' in value:
        schedule = replace(schedule, recency_ratio=_number(value['recency_ratio'], 'recency_ratio', 1.0))
    if 'recency_half_life' in value:
        schedule = replace(schedule, recency_half_life=_number(value['recency_half_life'], 'recency_half_life', strict=True))
    if 'image_mode' in value:
        if value['image_mode'] not in IMAGE_MODES:
            raise ValueError(f'image_mode must be one of {", ".join(IMAGE_MODES)}')
        schedule = replace(schedule, image_mode=value['image_mode'])
    return schedule


def override(schedule: Schedule, changes: dict) -> Schedule:
    """`schedule` with `changes` (scheduler fields) applied, checked as a whole.

    A different scheduler keeps the budget and image_mode and takes its own
    defaults for the rest; a field the resulting scheduler does not take is an
    error.
    """
    name = changes.get('scheduler') or schedule.scheduler
    values = schedule.settings() if name == schedule.scheduler else {'scheduler': name, 'budget': schedule.budget}
    if schedule.image_mode != 'budget_fit':
        values['image_mode'] = schedule.image_mode
    values.update({key: value for key, value in changes.items() if value is not None})
    return parse_schedule(values)


ARGUMENTS = ('scheduler', 'budget', 'k', 'recency_ratio', 'recency_half_life', 'image_mode')
ARGUMENTS_HELP = ('a scheduler name (' + ', '.join(SCHEDULERS) + '), a budget (60000 or 60k), and key=value for '
                  + ', '.join(ARGUMENTS) + ', e.g. "proportional 60k" or "budget=20k k=4"')
_BUDGET = re.compile(r'(\d+(?:\.\d+)?)([km]?)', re.IGNORECASE)


def _budget(text: str) -> int:
    match = _BUDGET.fullmatch(text.replace('_', ''))
    if not match:
        raise ValueError(f'budget must be a whole number of tokens, like 60000 or 60k, not {text!r}')
    value = float(match.group(1)) * {'': 1, 'k': 1_000, 'm': 1_000_000}[match.group(2).lower()]
    if value != int(value):
        raise ValueError(f'budget must be a whole number of tokens, not {text!r}')
    return int(value)


def _argument(key: str, text: str):
    if key == 'budget':
        return _budget(text)
    if key == 'k':
        if not text.isdigit():
            raise ValueError(f'k must be a whole number, not {text!r}')
        return int(text)
    if key in ('recency_ratio', 'recency_half_life'):
        try:
            return float(text)
        except ValueError:
            raise ValueError(f'{key} must be a number, not {text!r}') from None
    return text


def parse_arguments(text: str | None) -> dict:
    """One-off scheduler settings from a compaction command's arguments: `proportional 60k`, `budget=20k k=4`.

    Accepts a scheduler name, a bare budget and key=value pairs (keys may use
    - for _), each setting at most once. Raises ValueError, naming what it
    accepts, on anything else.
    """
    changes: dict = {}

    def put(key, value, word):
        if key in changes:
            raise ValueError(f'{key} is given twice ({word!r})')
        changes[key] = value

    for word in (text or '').split():
        key, separator, value = word.partition('=')
        key = key.lower().replace('-', '_')
        try:
            if separator:
                if key not in ARGUMENTS:
                    raise ValueError(f'unknown setting {key!r}')
                if not value:
                    raise ValueError(f'{key} has no value')
                put(key, _argument(key, value), word)
            elif key in SCHEDULERS:
                put('scheduler', key, word)
            elif word[:1].isdigit():
                put('budget', _budget(word), word)
            else:
                raise ValueError(f'unknown argument {word!r}')
        except ValueError as error:
            raise ValueError(f'{error}. It accepts {ARGUMENTS_HELP}') from None
    return changes


def _name(value, where):
    """A model or effort name, or None."""
    if value is not None and (not isinstance(value, str) or not value or value.startswith('-') or '\0' in value):
        raise ValueError(f'{where} must be a name, or null')
    return value


def _fallback(value, where):
    """The fallback model's name, or None for none: false, or "false" as the settings screen writes it. null
    never gets here: it is the harness's default (Config.for_harness)."""
    if value is False or value == 'false':
        return None
    if value is not None and (not isinstance(value, str) or not value or value.startswith('-') or '\0' in value):
        raise ValueError(f'{where} must be a model name, null for the default, or false for none')
    return value


def _settings(value, where) -> Settings:
    enabled = value.get('enabled', False)
    if not isinstance(enabled, bool):
        raise ValueError(f'{where}: enabled must be true or false')
    default = parse_schedule(value.get('default', {}), f'{where}: default')
    builder = value.get('builder', {})
    if not isinstance(builder, dict):
        raise ValueError(f'{where}: builder must be an object')
    background = builder.get('background', True)
    if not isinstance(background, bool):
        raise ValueError(f'{where}: builder.background must be true or false')
    limits = _fields(builder.get('rate_limit', {}), RATE_LIMIT, f'{where}: builder.rate_limit')
    waits = _fields(limits.get('wait_seconds', {}), WAIT_SECONDS, f'{where}: builder.rate_limit.wait_seconds')
    rate_limit = RateLimit(
        _integer(limits.get('retries', 10), f'{where}: rate_limit.retries'),
        _number(waits.get('first', 20), f'{where}: wait_seconds.first', strict=True),
        _number(waits.get('multiplier', 2), f'{where}: wait_seconds.multiplier', 1.0),
        _number(waits.get('max', 300), f'{where}: wait_seconds.max', strict=True))
    if rate_limit.maximum < rate_limit.first:
        raise ValueError(f'{where}: wait_seconds.max must be at least wait_seconds.first')
    return Settings(enabled, default, Builder(
        model=_name(builder.get('model'), f'{where}: builder.model'),
        fallback_model=_fallback(builder.get('fallback_model'), f'{where}: builder.fallback_model'),
        effort=_name(builder.get('effort'), f'{where}: builder.effort'),
        transport_retries=(None if builder.get('transport_retries') is None else
                           _integer(builder['transport_retries'], f'{where}: builder.transport_retries')),
        options={key: item for key, item in builder.items() if key not in BUILDER},
        background=background,
        concurrency=_integer(builder.get('concurrency', 1), f'{where}: builder.concurrency', 1),
        turn_retries=_integer(builder.get('turn_retries', 3), f'{where}: builder.turn_retries'), rate_limit=rate_limit))


def parse(value, root=None) -> Config:
    """Settings as written: schema 2 (plugin-settings/compaction.json) or schema 1 (compaction.json, the default).
    `root` is the universe they are for: an opt-in family's harness under another name is known only through it."""
    if isinstance(value, dict) and 'builder' in value:
        raise ValueError('builder settings belong to one harness: move them to harnesses.<name>.builder')
    value, unknown = _set_aside(value, root) if isinstance(value, dict) else (value, [])
    value = _fields(value, ('schema', *SHARED, 'harnesses'), 'compaction settings')
    schema = value.get('schema', 1)
    if schema not in (1, 2):
        raise ValueError(f'Unsupported compaction settings schema {schema!r}')
    if schema == 2 and 'enabled' in value:
        raise ValueError('"enabled" is not a setting: plugins.json turns compaction on or off (mv2 plugins enable '
                         'or disable compaction); harnesses.<name>.enabled: false turns one harness off')
    harnesses = value.get('harnesses', {})
    if not isinstance(harnesses, dict):
        raise ValueError('harnesses must map harness names to settings')
    for name, override in harnesses.items():
        _fields(override, (*SECTION, *_options_for(root, name)), f'harnesses.{name}')
    shared = {key: value[key] for key in SHARED if key in value}
    if schema == 2:
        shared['enabled'] = True  # the plugin is on wherever these settings are read
    config = Config(shared, dict(harnesses), schema, tuple(unknown), root)
    # Report a mistake in any section now, not when that harness first compacts (its family's options included).
    _settings(config.shared, 'compaction settings')
    for name in harnesses:
        config.for_harness(name)
    return config


class Unusable(ValueError):
    """The universe's compaction settings cannot be used: tree compaction acts as off there."""


class NotConverted(Unusable):
    """The universe still has its pre-plugin compaction.json and no plugin-settings/compaction.json."""


def path(root) -> Path:
    """The universe's settings file, plugin-settings/compaction.json."""
    return Path(root) / SETTINGS


def not_converted(root) -> bool:
    """Whether the universe still has its pre-plugin compaction.json and no settings file yet."""
    return (Path(root) / LEGACY).is_file() and not (Path(root) / SETTINGS).exists()


def load(root) -> Config:
    """The universe's settings; a missing file means the defaults.

    It fails closed (NotConverted) while a pre-plugin compaction.json waits to be
    converted: never the defaults in place of that universe's real settings.
    """
    if not_converted(root):
        raise NotConverted(NOT_CONVERTED)
    file = path(root)
    try:
        return parse(json.loads(file.read_text()) if file.exists() else {'schema': 2}, root)
    except ValueError as error:
        raise Unusable(f'{file}: {error}') from error


def agent_file(agent_dir) -> Path:
    return Path(agent_dir) / 'compaction' / 'config.json'


def schedule_for(agent_dir, settings: Settings) -> tuple[Schedule, str]:
    """The agent's scheduler and where it came from: `agent` or `universe`."""
    path = agent_file(agent_dir)
    if not path.exists():
        return settings.default, 'universe'
    try:
        return parse_schedule(json.loads(path.read_text()), str(path)), 'agent'
    except ValueError as error:
        raise ValueError(f'{path}: {error}') from error


def save_schedule(agent_dir, schedule: Schedule | None):
    """Give the agent its own scheduler, or with None return it to the universe default."""
    path = agent_file(agent_dir)
    if schedule is None:
        path.unlink(missing_ok=True)
    else:
        files.write_json(path, schedule.settings())


def describe(settings: Settings) -> dict:
    """Settings in effect, in the file's own shape."""
    builder, limits = settings.builder, settings.builder.rate_limit
    shown = {'model': builder.model, 'fallback_model': builder.fallback_model, 'effort': builder.effort,
             'transport_retries': builder.transport_retries, **builder.options, 'background': builder.background, 'concurrency': builder.concurrency,
             'turn_retries': builder.turn_retries,
             'rate_limit': {'retries': limits.retries,
                            'wait_seconds': {'first': limits.first, 'multiplier': limits.multiplier, 'max': limits.maximum}}}
    return {'enabled': settings.enabled, 'default': settings.default.settings(), 'builder': shown}
