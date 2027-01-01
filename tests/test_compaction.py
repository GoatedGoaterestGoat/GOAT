"""Harness-neutral tree compaction: settings, schedulers, trees, builds, one compaction and its entry points.

A fake CompactionSource stands in for a harness, so these tests exercise exactly
the protocol the generic code relies on, with no model or harness process.
"""
import ast
import io
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import shutil
import threading
import time
import unittest
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from compaction_support import PLUGIN, BaseTest, compaction, configure
from multiverse.plugins import api
from multiverse.store import write


entry, config, levels, pipeline, schedule = (compaction(f'engine.{name}')
                                              for name in ('actions', 'config', 'levels', 'pipeline', 'schedule'))
Build, BuildFailed, Cancelled, Reporter = (getattr(compaction('engine.build'), name)
                                           for name in ('Build', 'BuildFailed', 'Cancelled', 'Reporter'))
Leaf, Node, Turn, tree_from_record, tree_record = (getattr(compaction('engine.model'), name)
                                                   for name in ('Leaf', 'Node', 'Turn', 'tree_from_record', 'tree_record'))
Merge, MergeError = compaction('engine.protocol').Merge, compaction('engine.protocol').MergeError
Store, AgentGone = compaction('engine.store').Store, getattr(compaction('engine.store'), 'AgentGone', None)

FAST = config.Builder(rate_limit=config.RateLimit(retries=3, first=0.01, multiplier=2, maximum=0.05))


def leaf(name, tokens=100, kind='text'):
    return Leaf(kind, (name,), tokens, preview=name, content={'text': name})


def turn(name, count=4, tokens=100):
    return Turn(name, leaf(f'{name}-prompt', 5, 'user_text'), [leaf(f'{name}-{i}', tokens) for i in range(count)])


class FakeSource:
    """A harness whose model always merges the first two entries, unless told to fail first."""

    harness = 'fake'
    keeps_images = True
    builder_defaults = {'model': 'fake-model'}

    def __init__(self, turns=(), failures=()):
        self._turns = list(turns)
        self.failures = list(failures)  # MergeErrors to raise, in order, before succeeding
        self.calls = 0
        self.rendered = None
        self.cancelled = False
        self.still_storing = []  # what storing() answers, one call at a time; then False
        self.summary_calls = []  # (parts, instruction) of each span summary run, in order
        self.summary_failures = []  # MergeErrors summarize() raises, in order, before succeeding
        self.summaries = None
        self.fallback_unused = None  # what fallback_problem() answers

    def unavailable(self):
        return None

    def check_builder(self, builder):
        if builder.options:
            raise ValueError(f'unknown fake settings: {sorted(builder.options)}')

    def fallback_problem(self, builder):
        return self.fallback_unused

    def session_id(self):
        return None

    def turns(self, live=None, patient=True):
        return [Turn(t.id, t.prompt, list(t.leaves), dropped=t.dropped, omitted=t.omitted) for t in self._turns]

    def verify(self, offered):
        pass

    def completed(self, turns, marker):
        return turns if marker == 'all' else turns[:-1]

    def ended(self, turns, marker):
        return turns if marker == 'all' else turns[:-1]

    def storing(self, turns, marker):
        return self.still_storing.pop(0) if self.still_storing else False

    def merge(self, turn, frontier, builder):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return Merge(0, 2, f'summary of {len(frontier)}')

    def summarize(self, parts, instruction, system, builder):
        self.summary_calls.append((parts, instruction))
        if self.summary_failures:
            raise self.summary_failures.pop(0)
        first, last = re.search(r'turns (\d+)–(\d+)', instruction).groups()
        return f'<summary>what happened in turns {first}-{last}</summary>'

    def render(self, turns, frontiers, offered, images, summaries=()):
        self.rendered = {t.id: frontiers[t.id] for t in turns}
        self.images = images
        self.summaries = list(summaries)
        messages = [{'text': text} for text in summaries]
        messages += [{'text': getattr(entry, 'summary', None) or entry.preview} for t in turns for entry in frontiers[t.id]]
        return {'messages': messages, 'count': len(messages)}

    def cancel(self):
        self.cancelled = True


class Events:
    def __init__(self):
        self.items = []

    def __call__(self, event):
        self.items.append(event)

    def of(self, name):
        return [event for event in self.items if event['event'] == name]


class AgentTest(BaseTest):
    """A universe with agent `a`, its folder holding properties.json as every real agent's does."""

    def setUp(self):
        super().setUp()
        self.make_agent()

    def make_agent(self):
        agent = self.root / 'state/agents/a'
        agent.mkdir(parents=True, exist_ok=True)
        write(agent / 'properties.json', {'id': 'a', 'name': 'a', 'harness': 'fake'})


class SettingsTest(AgentTest):
    def setUp(self):
        super().setUp()
        # These start without a settings file; the template ships one.
        (self.root / config.SETTINGS).unlink(missing_ok=True)

    def test_an_unconverted_compaction_json_is_never_read_as_defaults_or_hidden_by_a_save(self):
        """A pre-plugin compaction.json fails closed until mv2 converts it, a save then refuses (it would hide the file
        for good), and once plugin-settings exists it is the only file read; defaults or lost settings go unseen."""
        command = compaction('command')
        command.save_settings(self.root, {'default': {'budget': 5}})
        written = json.loads((self.root / 'plugin-settings' / 'compaction.json').read_text())
        self.assertEqual(written, {'schema': 2, 'default': {'budget': 5}})
        write(self.root / 'compaction.json', {'enabled': True, 'default': {'budget': 7}})
        (self.root / 'plugin-settings' / 'compaction.json').unlink()
        self.assertTrue(config.not_converted(self.root))
        self.assertEqual(config.path(self.root), self.root / 'plugin-settings' / 'compaction.json')
        with self.assertRaisesRegex(config.NotConverted, 'compaction.json has not been converted: run mv2 plugins migrate'):
            config.load(self.root)
        with self.assertRaisesRegex(ValueError, 'has not been converted'):
            command.save_settings(self.root, {'default': {'budget': 6}})  # it would hide compaction.json for good
        self.assertFalse((self.root / 'plugin-settings' / 'compaction.json').exists())
        self.assertIn('has not been converted', command.overview(self.root)['problem'])
        write(self.root / 'plugin-settings' / 'compaction.json',
              {'schema': 2, 'default': {'budget': 9}, 'harnesses': {'codex': {'enabled': False}}})
        loaded = config.load(self.root)  # compaction.json is never read
        self.assertFalse(config.not_converted(self.root))
        self.assertEqual((config.path(self.root).parent.name, loaded.schema), ('plugin-settings', 2))
        self.assertEqual((loaded.for_harness('claude').enabled, loaded.for_harness('claude').default.budget), (True, 9))
        self.assertFalse(loaded.for_harness('codex').enabled)  # one harness opted out

    def test_the_plugins_defaults_match_its_builder_and_mv2s_base_template_leaves_it_off(self):
        """The defaults file is what a universe without settings gets and can drift silently from the builder's own
        defaults, a template turning compaction on would spend tokens in every new universe, and a key GOAT doesn't
        know in mv2's base would reach every new universe as a settings note."""
        ClaudeCompaction = compaction('sources.claude').ClaudeCompaction
        from multiverse.plugins import config as plugins_config
        import multiverse
        base = Path(multiverse.__file__).resolve().parent / 'templates' / 'base'
        defaults = json.loads((Path(config.__file__).resolve().parents[1] / 'defaults' / 'settings.json').read_text())
        self.assertEqual(config.parse(defaults).schema, 2)
        self.assertEqual(defaults['harnesses']['claude']['builder']['model'], ClaudeCompaction.builder_defaults['model'])
        self.assertFalse((base / config.LEGACY).exists())
        self.assertFalse(plugins_config.load(base).enabled.get('compaction', False))
        if (base / config.SETTINGS).exists():  # since 2026-12-04, only Sonnet 4.6 as Claude's fallback
            shipped = json.loads((base / config.SETTINGS).read_text())
            self.assertEqual(config.parse(shipped).schema, 2)

            def keys(value, at=()):
                return ({key for name, inner in value.items() for key in keys(inner, at + (name,))}
                        if isinstance(value, dict) and value else {at})
            self.assertLessEqual(keys(shipped), keys(defaults))

    def test_an_opt_in_harness_is_on_only_where_its_own_section_turns_it_on(self):
        """A source added for another harness would otherwise be on in every universe that uses GOAT today, refusing
        its launches there; and a harness with no default builder model must say to choose one, not build with none."""
        support = compaction('support')
        families = {'terra': 'codex'}
        rows = [  # (settings for harnesses, harness, on)
            ({}, 'claude', True),  # Claude stays on with the plugin
            ({}, 'codex', False),
            ({'codex': {'enabled': True}}, 'codex', True),
            ({'codex': {'enabled': False}}, 'codex', False),
            ({'codex': {'builder': {'model': 'x'}}}, 'codex', False),  # builder settings alone don't turn it on
            ({}, 'terra', False),  # a Codex harness under another name
            ({'terra': {'enabled': True}}, 'terra', True),
        ]
        with patch.object(config, 'OPT_IN', {'codex'}), patch.object(config, 'FAMILY', lambda root, name: families.get(name, name)):
            for harnesses, harness, on in rows:
                with self.subTest(harnesses=harnesses, harness=harness):
                    write(self.root / config.SETTINGS, {'schema': 2, 'harnesses': harnesses})
                    self.assertEqual(config.load(self.root).for_harness(harness).enabled, on)
            # Settings parsed before they are written (a settings edit, the screen, a refusal) know the alias too.
            parsed = config.parse({'schema': 2}, self.root)
            self.assertFalse(parsed.for_harness('terra').enabled)
            self.assertTrue(config.parse({'schema': 2, 'harnesses': {'terra': {'enabled': True}}}, self.root)
                            .for_harness('terra').enabled)
        # A harness with no default builder model: off, nothing to say (or every universe using GOAT gets a problem);
        # on, it asks for one; given one, it's fine.
        checked = []
        descriptor = SimpleNamespace(BUILDER_DEFAULTS={'effort': 'low'}, check_builder=lambda *a: checked.append(a))
        sources = {**support.SOURCES, 'fake': (descriptor, 'X')}
        rows = [({}, True, None), ({'enabled': True}, False, 'harnesses.fake.builder: model: choose the model'),
                ({'enabled': True, 'builder': {'model': 'm'}}, True, None)]
        with patch.object(support, 'SOURCES', sources), patch.object(config, 'OPT_IN', {'fake'}):
            for section, usable, problem in rows:
                with self.subTest(section=section):
                    write(self.root / config.SETTINGS, {'schema': 2, 'harnesses': {'fake': section}})
                    for loaded in (None, config.parse({'schema': 2, 'harnesses': {'fake': section}}, self.root)):
                        settings, said = support.state(self.root, 'fake', 'fake', loaded)
                        self.assertEqual(settings is not None, usable)
                        if problem:
                            self.assertIn(problem, said)
                        else:
                            self.assertIsNone(said)

    def test_a_setting_a_source_adds_is_known_and_checked_only_for_its_familys_harnesses(self):
        """A harness's own setting (Codex's trigger) must be read where its source declares it, with its default and its
        check, and stay an unknown key elsewhere: read anywhere, a typo in another section would silently apply."""
        def percent(value, where):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 75:
                raise ValueError(f'{where} must be a whole number from 1 to 75')
            return value
        families = {'terra': 'codex'}
        with patch.object(config, 'SECTION_OPTIONS', {'codex': {'trigger_percent': (percent, 65)}}), \
                patch.object(config, 'FAMILY', lambda root, name: families.get(name, name)):
            rows = [  # (harness sections, harness, its options, unknown keys)
                ({'codex': {'trigger_percent': 50}}, 'codex', {'trigger_percent': 50}, []),
                ({}, 'codex', {'trigger_percent': 65}, []),  # the default
                ({'terra': {'trigger_percent': 40}}, 'terra', {'trigger_percent': 40}, []),  # a Codex alias
                ({'claude': {'trigger_percent': 50}}, 'claude', {}, ['harnesses.claude.trigger_percent']),
            ]
            for harnesses, harness, options, unknown in rows:
                with self.subTest(harnesses=harnesses):
                    value = {'schema': 2, 'harnesses': harnesses}
                    write(self.root / config.SETTINGS, value)
                    for loaded in (config.load(self.root), config.parse(value, self.root)):
                        self.assertEqual(loaded.for_harness(harness).options, options)
                        self.assertEqual(list(loaded.unknown), unknown)
                    self.assertEqual(list(config.written(value, self.root).unknown), unknown)
            for bad in (0, 76, True, '50'):
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'harnesses.codex: trigger_percent must be'):
                    config.parse({'schema': 2, 'harnesses': {'codex': {'trigger_percent': bad}}}, self.root)

    def test_each_harness_has_its_own_builder_and_may_replace_the_shared_settings(self):
        """Layered resolution (harness defaults, the file's builder, a harness's own default replacing the shared one,
        opt-outs) is easy to get subtly wrong, and a wrong value just builds differently."""
        write(self.root / 'plugin-settings' / 'compaction.json', {
            'schema': 2, 'default': {'scheduler': 'proportional', 'budget': 900},
            'harnesses': {'claude': {'builder': {
                              'effort': 'high', 'claude_max_retries': 5, 'gateway': 'eu',
                              'rate_limit': {'retries': 4, 'wait_seconds': {'first': 5, 'max': 60}}}},
                          'codex': {'enabled': False, 'default': {'scheduler': 'uniform', 'budget': 10},
                                    'builder': {'model': 'gpt-x'}}}})
        loaded = config.load(self.root)
        claude = loaded.for_harness('claude', {'model': 'sonnet', 'effort': 'medium', 'claude_max_retries': 3})
        codex = loaded.for_harness('codex', {'model': 'codex-default', 'effort': 'medium'})
        pi = loaded.for_harness('pi')
        self.assertEqual([claude.enabled, codex.enabled, pi.enabled], [True, False, True])  # codex opted out
        # claude_max_retries is an earlier GOAT's name for transport_retries, still read; any other field is the
        # harness's own option.
        self.assertEqual((claude.builder.model, claude.builder.effort, claude.builder.transport_retries,
                          claude.builder.options), ('sonnet', 'high', 5, {}))
        # A harness's options are those its builder defaults name; another is set aside and named, never refused.
        self.assertEqual(loaded.unknown_options('claude', {'model': 'sonnet', 'claude_max_retries': 3}), ['gateway'])
        self.assertEqual((claude.builder.rate_limit.retries, claude.builder.rate_limit.first,
                          claude.builder.rate_limit.maximum), (4, 5.0, 60.0))
        self.assertEqual(claude.default.scheduler, 'proportional')
        self.assertEqual((codex.builder.model, codex.builder.effort, codex.builder.options), ('gpt-x', 'medium', {}))
        self.assertEqual(codex.builder.rate_limit, config.RateLimit())
        self.assertEqual(codex.default, config.Schedule('uniform', 10))
        self.assertEqual(config.describe(claude)['builder']['transport_retries'], 5)
        both = config.parse({'schema': 2, 'harnesses': {'claude': {'builder': {'claude_max_retries': 5,
                                                                            'transport_retries': 2}}}})
        self.assertEqual(both.for_harness('claude', {'claude_max_retries': 3}).builder.transport_retries, 2)  # the new name wins
        # Claude's defaults store the old name too: read as the field, never left over as an unknown option.
        plain = config.parse({'schema': 2}).for_harness('claude', {'claude_max_retries': 3})
        self.assertEqual((plain.builder.transport_retries, plain.builder.options), (3, {}))

    def test_mistakes_are_refused_with_their_place(self):
        """A settings mistake (a misplaced section, a top-level enabled, a bad value) is refused with where it is,
        never silently ignored; a key GOAT doesn't know is set aside and named instead (the next test)."""
        cases = [({'enabled': 'yes'}, 'enabled'), ({'default': {'scheduler': 'nope'}}, 'Unknown scheduler'),
                 ({'default': {'scheduler': 'uniform', 'k': 2}}, 'does not take'),
                 ({'builder': {'model': 'sonnet'}}, 'belong to one harness'),
                 ({'harnesses': {'claude': {'builder': {'concurrency': 0}}}}, 'concurrency'),
                 ({'harnesses': {'claude': {'builder': {'rate_limit': {'wait_seconds': {'first': 10, 'max': 5}}}}}}, 'max'),
                 ({'harnesses': {'claude': {'builder': {'model': ''}}}}, 'harnesses.claude'),
                 ({'harnesses': {'claude': {'builder': {'fallback_model': 5}}}}, 'fallback_model'),
                 ({'schema': 2, 'enabled': True}, 'plugins.json turns compaction on or off'),
                 ({'schema': 3}, 'Unsupported')]
        for value, expected in cases:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, expected):
                    config.parse(value)  # what every settings file and every conversion goes through


    def test_a_key_goat_does_not_know_is_set_aside_and_named_wherever_it_is(self):
        """The user's rule: a settings file a newer GOAT wrote keeps an older one working, so an unknown key is ignored,
        not refused; but it is named (mv2 doctor, the settings screen), or a typo would pass unseen."""
        value = {'schema': 2, 'colour': 1, 'default': {'scheduler': 'uniform', 'colour': 2},
                 'harnesses': {'claude': {'colour': 3, 'default': {'colour': 4},
                                          'builder': {'rate_limit': {'colour': 5, 'wait_seconds': {'colour': 6}}}}}}
        loaded = config.parse(value)
        self.assertEqual(sorted(loaded.unknown), ['colour', 'default.colour', 'harnesses.claude.builder.rate_limit.colour',
                                                  'harnesses.claude.builder.rate_limit.wait_seconds.colour',
                                                  'harnesses.claude.colour', 'harnesses.claude.default.colour'])
        self.assertEqual(loaded.for_harness('codex').default.scheduler, 'uniform')  # what it knows still applies
        self.assertEqual(config.parse({'schema': 2}).unknown, ())


class PublicApiTest(unittest.TestCase):
    def test_goats_own_code_imports_only_mv2s_public_plugin_modules(self):
        """GOAT's code imports only multiverse.plugins.api and, for its screen, multiverse.plugins.ui: any other mv2
        module still imports today, so nothing fails until mv2 renames what GOAT reached into."""
        public = {'multiverse.plugins.api', 'multiverse.plugins.ui'}
        found = []
        for path in sorted(PLUGIN.rglob('*.py')):
            if 'tests' in path.relative_to(PLUGIN).parts:
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [f'{node.module}.{alias.name}' if node.module in ('multiverse', 'multiverse.plugins') else node.module
                             for alias in node.names]
                else:
                    continue
                found += [f'{path.relative_to(PLUGIN)}: {name}' for name in names
                          if (name == 'multiverse' or name.startswith('multiverse.')) and name not in public]
        self.assertEqual(found, [])


class ArgumentsTest(unittest.TestCase):
    def test_a_compaction_commands_arguments_are_one_off_scheduler_settings_or_refused(self):
        """/compact's free text is read as the setting it names (60k, 1.5M, aliases) or refused; a misread budget (60k
        as 60) or an ignored "keep the plan" silently compacts to almost nothing."""
        cases = {'': {}, '  ': {}, 'proportional 60k': {'scheduler': 'proportional', 'budget': 60000},
                 'budget=20k k=4': {'budget': 20000, 'k': 4}, '1.5M': {'budget': 1500000}, 'BUDGET=60_000': {'budget': 60000},
                 'scheduler=recency_boosted recency-ratio=2.5 recency_half_life=8':
                     {'scheduler': 'recency_boosted', 'recency_ratio': 2.5, 'recency_half_life': 8.0},
                 'image_mode=keep_all uniform': {'image_mode': 'keep_all', 'scheduler': 'uniform'}}
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(config.parse_arguments(text), expected)
        self.assertEqual(config.parse_arguments(None), {})
        refused = {'keep the plan': "unknown argument 'keep'", 'colour=red': "unknown setting 'colour'",
                   'budget=': 'budget has no value', 'budget=lots': 'budget must be a whole number',
                   '0.5': 'budget must be a whole number', 'k=two': 'k must be a whole number',
                   'recency_ratio=high': 'recency_ratio must be a number', '60k budget=1': 'budget is given twice',
                   'uniform proportional': 'scheduler is given twice'}
        for text, expected in refused.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    config.parse_arguments(text)
                self.assertIn(expected, str(caught.exception))


class ScheduleTest(unittest.TestCase):
    def test_shares_stay_within_the_budget_and_last_k_raw_keeps_its_tail_whole(self):
        """Budget arithmetic (prompt text off the top, the raw tail whole even at budget 0, every scheduler within its
        budget) is easy to get off by a term, and a wrong share only compacts more or less than asked."""
        five, four = [turn(f't{i}') for i in range(5)], [turn(f't{i}') for i in range(4)]
        # With budget 1000: (1000 - 4 * 5 - 800) / 2 for each earlier turn.
        for turns, value, expected in ((five, config.Schedule('last_k_raw', 0, 2), [0, 0, 0, 400, 400]),
                                       (four, config.Schedule('last_k_raw', 1000, 2), [90, 90, 400, 400])):
            with self.subTest(schedule=value):
                shares, _ = schedule.allocate(turns, value)
                self.assertEqual([shares[t.id] for t in turns], expected)
        shares, _ = schedule.allocate(five, config.Schedule('last_k_raw', 0, 2))
        self.assertEqual([schedule.needs_tree(t, shares[t.id]) for t in five], [True, True, True, False, False])
        shares, _ = schedule.allocate(five, config.Schedule('last_k_raw', 300, 0))
        self.assertEqual(sum(shares.values()), 300 - 5 * 5)  # the prompts' text comes off the top
        turns = [turn('a', 2), turn('b', 8), turn('c', 4, tokens=500)]
        for name in ('proportional', 'uniform', 'recency_boosted'):
            with self.subTest(name=name):
                shares, _ = schedule.allocate(turns, config.Schedule(name, 1000))
                self.assertLessEqual(sum(shares.values()), 1000)
                self.assertEqual(set(shares), {'a', 'b', 'c'})
        boosted, _ = schedule.allocate([turn('old'), turn('new')], config.Schedule('recency_boosted', 1000))
        self.assertGreater(boosted['new'], boosted['old'])

    def test_expansion_undoes_the_newest_merges_that_fit(self):
        """Which merges a share undoes is an off-by-one away from showing the wrong level of a tree, silently."""
        leaves = [leaf(f'l{i}', 100) for i in range(4)]
        first = Node(0, leaves[:2], 'a', 10)
        second = Node(1, leaves[2:], 'b', 10)
        root = Node(2, [first, second], 'root', 5)
        self.assertEqual(schedule.expand(root, 0), [root])
        self.assertEqual(schedule.expand(root, 20), [first, second])
        self.assertEqual(schedule.expand(root, 210), [first, *leaves[2:]])
        self.assertEqual(schedule.expand(root, 400), leaves)
        whole = Turn('t', None, leaves, root)
        self.assertEqual(schedule.frontier_for(whole, 400), leaves)
        with self.assertRaisesRegex(ValueError, 'needs a summary tree'):
            schedule.frontier_for(Turn('t', None, leaves), 10)


class TreeRecordTest(unittest.TestCase):
    def test_trees_store_leaves_by_reference_and_go_stale_with_their_turn(self):
        """A stored tree applied to a turn that has changed would put its summaries over other content, unseen."""
        t = turn('t', 3)
        node = Node(0, t.leaves[:2], 'first two', 3)
        root = Node(1, [node, t.leaves[2]], 'all', 2)
        record = tree_record(t, root)
        self.assertNotIn('content', json.dumps(record))
        self.assertEqual(record['leaves'][0], {'kind': 'text', 'refs': ['t-0'], 'tokens': 100})
        rebuilt = tree_from_record(turn('t', 3), record)
        self.assertEqual([child.summary if isinstance(child, Node) else child.refs for child in rebuilt.children],
                         ['first two', ('t-2',)])
        self.assertIsNone(tree_from_record(turn('t', 4), record))
        changed = turn('t', 3)
        changed.leaves[1] = leaf('other')
        self.assertIsNone(tree_from_record(changed, record))


class StoreTest(AgentTest):
    def test_locks_are_exclusive_and_a_dead_holders_lock_is_cleared(self):
        """Two builders on one turn double its model calls, and a dead builder's lock left in place would stop that
        turn's tree for good."""
        store = Store(self.root / 'state/agents/a')
        held = store.turn_lock('turn', 'test')
        self.assertIsNotNone(held)
        self.assertIsNone(store.turn_lock('turn', 'test'))
        self.assertEqual(store.turn_holder('turn')['purpose'], 'test')
        held.release()
        self.assertIsNone(store.turn_holder('turn'))
        finished = subprocess.run([sys.executable, '-c', 'import os; print(os.getpid())'], capture_output=True, text=True)
        lock = store.trees / 'turn.lock'
        lock.write_text(json.dumps({'pid': int(finished.stdout), 'host': os.uname().nodename, 'token': 'old'}))
        self.assertIsNotNone(store.turn_lock('turn', 'test'))


class QuickCancel(threading.Event):
    """A cancel event whose waits poll every 20 ms, so a build waiting on another builder notices its tree at once."""

    def wait(self, timeout=None):
        return super().wait(None if timeout is None else min(timeout, 0.02))


class BuildTest(AgentTest):
    def setUp(self):
        super().setUp()
        self.store = Store(self.root / 'state/agents/a')
        self.events = Events()
        self.reporter = Reporter(self.store, self.events)

    def test_a_failed_turn_is_reported_as_failed_once_never_as_built(self):
        """--build printed "built 1/1 turn(s)" for a turn whose every merge failed, and the log said "failed: failed:";
        a person reading either believes the tree was built."""
        source = FakeSource([turn('t', 3)], failures=[MergeError('failed', 'claude exited 1')] * 30)
        failures = Build(source, self.store, FAST, self.reporter).turns(source.turns())
        self.assertEqual(list(failures), ['t'])
        built = [event for event in self.events.of('progress') if event.get('phase') == 'built']
        self.assertEqual(built[-1].get('failed'), 1)
        stderr = io.StringIO()
        with patch('sys.stderr', stderr):
            compaction('command')._stderr(built[-1])
        self.assertIn('built 0/1 turn(s), 1 failed', stderr.getvalue())
        log = (self.store.directory / 'build.log').read_text()
        self.assertIn('failed: claude exited 1', log)
        self.assertNotIn('failed: failed:', log)

    def test_every_build_worker_runs_in_the_callers_context(self):
        """mv2 bounds the model runs of a plugin answering its history request through the calling thread's context
        (plugin API 1.30): a worker thread outside it would run past the request's deadline, unseen."""
        import contextvars
        bound = contextvars.ContextVar('bound', default=None)
        seen = []

        class Seeing(FakeSource):
            def merge(self, turn, frontier, builder):
                seen.append(bound.get())
                return super().merge(turn, frontier, builder)
        source = Seeing([turn('t1', 3), turn('t2', 3)])
        bound.set('the request')
        Build(source, self.store, replace(FAST, concurrency=2), self.reporter).turns(source.turns())
        self.assertEqual(seen, ['the request'] * 4)

    def test_a_tree_is_built_merge_by_merge_and_cached(self):
        """Each merge replaces exactly the span the model chose and the stored tree reloads to the same nodes; otherwise
        a summary silently stands over other leaves."""
        source = FakeSource([turn('t', 4)])
        t = source.turns()[0]
        self.assertEqual(Build(source, self.store, FAST, self.reporter).turns([t]), {})
        self.assertEqual(source.calls, 3)
        self.assertEqual(t.root.id, 2)
        self.assertEqual(t.root.children[-1].refs, ('t-3',))  # always merging the first two entries
        self.assertEqual([child.id for child in t.root.children[:1]], [1])
        again = source.turns()[0]
        self.assertTrue(self.store.load_tree(again))
        self.assertEqual(again.root.summary, t.root.summary)
        self.assertEqual(len(self.events.of('progress')), 4)

    def test_rate_limits_wait_as_their_schedule_says_and_retry_the_same_step(self):
        """Rate-limit waits grow to their cap, honour retry-after up to it, retry the same merge step and end at once on
        cancel; a wrong wait hammers the API or stalls a compaction (or its cancel) for minutes, unseen."""
        limits = config.RateLimit(first=20, multiplier=2, maximum=300)
        self.assertEqual([limits.wait(attempt) for attempt in range(1, 7)], [20, 40, 80, 160, 300, 300])
        self.assertEqual(limits.wait(1, retry_after=90), 90)
        self.assertEqual(limits.wait(1, retry_after=9000), 300)
        source = FakeSource([turn('t', 3)], [MergeError('rate_limit', 'HTTP 429'), MergeError('rate_limit', 'overloaded', 0.02)])
        t = source.turns()[0]
        start = time.monotonic()
        self.assertEqual(Build(source, self.store, FAST, self.reporter).turns([t]), {})
        self.assertGreaterEqual(time.monotonic() - start, 0.03)
        errors = self.events.of('error')
        self.assertEqual([(e['kind'], e['retrying'], e['attempt'], e['wait']) for e in errors],
                         [('rate_limit', True, 1, 0.01), ('rate_limit', True, 2, 0.02)])
        self.assertIn('rate_limit', self.store.status()['errors'][0]['kind'])
        self.assertIn('retry 1/3', (self.store.directory / 'build.log').read_text())
        source = FakeSource([turn('c', 3)], [MergeError('rate_limit', '429')])
        cancel = threading.Event()
        slow = config.Builder(rate_limit=config.RateLimit(retries=3, first=30, maximum=30))
        threading.Timer(0.2, cancel.set).start()
        with self.assertRaises(Cancelled):
            Build(source, self.store, slow, self.reporter, cancel).turns(source.turns())
        # A run that comes back cancelled (its harness stopped it) stops the build too, and records no failure.
        source = FakeSource([turn('x', 3)], [MergeError('cancelled', 'cancelled: stopped')])
        with self.assertRaises(Cancelled):
            Build(source, self.store, FAST, self.reporter).turns(source.turns())
        self.assertNotIn('x', self.store.status().get('failures', {}))

    def test_each_kind_of_failed_merge_is_retried_as_its_cause_allows(self):
        """A usage limit, or a merge the harness cannot run as it is ("Prompt is too long"), is never retried, a rate
        limit only until its retries run out (no turn retries on top), and a span that merges nothing fails the turn
        after its retries instead of looping; each wrong policy spins or spends tokens unseen."""
        class Degenerate(FakeSource):
            def merge(self, turn, frontier, builder):
                self.calls += 1
                return Merge(0, 1, 'too small')

        cases = [('usage limit', FakeSource([turn('u', 3)], [MergeError('usage_limit', 'limit reached')]), 1,
                  'usage_limit'),
                 ('cannot run', FakeSource([turn('c', 3)], [MergeError('cannot_run', 'too_long: Prompt is too long')]),
                  1, 'cannot_run'),
                 ('rate limit', FakeSource([turn('r', 3)], [MergeError('rate_limit', 'HTTP 429')] * 10), 4,
                  'still rate limited after 3 retries'),
                 ('a span that merges nothing', Degenerate([turn('i', 3)]), 4, 'invalid')]
        for name, source, calls, expected in cases:
            with self.subTest(name):
                events = Events()
                t = source.turns()[0]
                failures = Build(source, self.store, FAST, Reporter(self.store, events)).turns([t])
                self.assertIn(expected, failures[t.id])
                self.assertEqual(source.calls, calls)
                self.assertEqual([e['retrying'] for e in events.of('error')], [True] * (calls - 1) + [False])
                self.assertIn(t.id, self.store.status()['failures'])

    def test_a_turn_still_refused_after_its_retries_continues_with_the_fallback_model(self):
        """One refused turn fails the whole compaction, so the fallback model takes over from the merges already made,
        and no fallback fails the turn instead, as does one the harness won't run, which is then never asked. The
        person sees the first refusal and the outcome, never one per try (the user, 2026-12-06); a failure's reason is
        the compaction's own failure, never a notice too (qa-compaction saw seven lines for one turn)."""
        source = FakeSource([turn('t', 4)])
        original, models = source.merge, []
        refusals = iter([None, 'refused', 'refused', None, None])

        def merge(t, frontier, builder):
            models.append(builder.model)
            if next(refusals):
                raise MergeError('refused', 'no', flagged='Sonnet 5.5')
            return original(t, frontier, builder)
        source.merge = merge
        builder = config.Builder(model='strong', fallback_model='lenient', turn_retries=1, rate_limit=FAST.rate_limit)
        t = source.turns()[0]
        build = Build(source, self.store, builder, self.reporter)
        build.place([turn('earlier', 2), t])
        self.assertEqual(build.turns([t]), {})
        self.assertEqual(models, ['strong', 'strong', 'strong', 'lenient', 'lenient'])
        self.assertIn('turn t: strong refused 2 times; continuing with lenient', (self.store.directory / 'build.log').read_text())
        self.assertEqual(self.events.of('log'), [])  # build.log's lines are not the person's
        stored = json.loads(self.store.tree_path('t').read_text())
        self.assertEqual([merge['model'] for merge in stored['merges']], ['strong', 'lenient', 'lenient'])
        self.assertEqual([event['message'] for event in self.events.of('notice')], [
            "Sonnet 5.5's safeguards flagged the summary of turn 2 of 2. Trying again (up to 1 time).",
            'Turn 2: still flagged after 1 more try; the backup model lenient takes over '
            '(setting: harnesses.fake.builder.fallback_model).'])
        # Each way it can't go on, said once, with what to do. qa-compaction (2026-12-03): build.log said it continued
        # with a fallback the harness then refused to run.
        not_allowed = "the backup model lenient isn't allowed here. Add it to the models in harnesses/fake/harness.json"
        set_one = ('no backup model is set. Set one with `mv2 plugins settings compaction --set '
                   'harnesses.fake.builder.fallback_model=lenient`')
        cases = [('none set', config.Builder(model='strong', fallback_model=None, turn_retries=1,
                                             rate_limit=FAST.rate_limit), None, 2, f'strong refused it 2 times, and {set_one}'),
                 # reviewer-agy: with one retry, a notice on every try looks the same as one on the first
                 ('retried twice', config.Builder(model='strong', fallback_model=None, turn_retries=2,
                                                  rate_limit=FAST.rate_limit), None, 3, f'strong refused it 3 times, and {set_one}'),
                 ('not allowed', builder, not_allowed, 2, f'strong refused it 2 times, and {not_allowed}'),
                 # no retries: nothing to try again, and "1 time" (qa-compaction saw "1 times")
                 ('no retries', replace(builder, turn_retries=0), not_allowed, 1, f'strong refused it 1 time, and {not_allowed}'),
                 ('both refuse', builder, None, 4, 'strong and the backup lenient both refused it')]
        for name, chosen, unused, calls, reason in cases:
            with self.subTest(name):
                self.events.items.clear()
                source = FakeSource([turn('v', 3)], [MergeError('refused', 'no')] * 4)
                source.fallback_unused = unused
                source.builder_defaults = {**source.builder_defaults, 'fallback_model': 'lenient'}
                failures = Build(source, self.store, chosen, self.reporter).turns(source.turns())
                self.assertEqual(failures['v'], reason)
                self.assertEqual(source.calls, calls)
                first = ([f'strong refused the summary of turn v. Trying again (up to {chosen.turn_retries} '
                          f'time{"s" if chosen.turn_retries > 1 else ""}).'] if chosen.turn_retries else [])
                takeover = (['Turn v: still refused after 1 more try; the backup model lenient takes over '
                             '(setting: harnesses.fake.builder.fallback_model).'] if name == 'both refuse' else [])
                self.assertEqual([event['message'] for event in self.events.of('notice')], [*first, *takeover])
                self.assertEqual(self.events.of('log'), [])
        log = (self.store.directory / 'build.log').read_text()
        self.assertIn(f'turn v: strong refused 2 times; the fallback lenient is not used: {not_allowed}', log)
        self.assertIn(f'turn v: strong refused 1 time; the fallback lenient is not used: {not_allowed}', log)

    def test_a_turn_another_builder_holds_is_waited_for_or_left(self):
        """A compaction waits for the background builder's tree instead of paying for it twice, and the background
        builder leaves a turn another holds."""
        source = FakeSource([turn('t', 3)])
        t = source.turns()[0]
        held = self.store.turn_lock('t', 'background')
        self.assertEqual(Build(source, self.store, FAST, self.reporter).turns([t], wait=False), {})
        self.assertIsNone(t.root)

        def finish():
            time.sleep(0.3)
            other = source.turns()[0]
            node = Node(0, other.leaves, 'built elsewhere', 3)
            self.store.save_tree(other, node)
            held.release()
        threading.Thread(target=finish).start()
        self.assertEqual(Build(source, self.store, FAST, self.reporter, QuickCancel()).turns([t]), {})
        self.assertEqual(t.root.summary, 'built elsewhere')
        self.assertEqual(source.calls, 0)
        self.assertIn('waiting', [event['phase'] for event in self.events.of('progress')])

    def test_turns_build_in_parallel_up_to_the_concurrency(self):
        """Turns build at most `concurrency` at a time, as the user asked, so compaction does not trip the rate limit;
        more workers (max_workers=len(turns), or None) show only as retries in build.log, so a break goes unnoticed."""
        active, peak, lock = [0], [0], threading.Lock()
        source = FakeSource([turn(f't{i}', 3) for i in range(4)])
        original = source.merge

        def merge(t, frontier, builder):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.05)
            with lock:
                active[0] -= 1
            return original(t, frontier, builder)
        source.merge = merge
        Build(source, self.store, config.Builder(concurrency=2), self.reporter).turns(source.turns())
        self.assertEqual(peak[0], 2)
        self.assertEqual(self.store.tree_count(), 4)


class PipelineTest(AgentTest):
    def agent(self, source, schedule_=None):
        settings = config.Settings(True, schedule_ or config.Schedule('last_k_raw', 0, 2), FAST)
        return pipeline.Agent(self.root, self.root / 'state/agents/a', 'fake', settings, source)

    def test_compaction_builds_only_missing_trees_and_keeps_the_last_turns_raw(self):
        """Which turns become trees, raw rows or nothing (a dropped /context turn) decides what the agent keeps, and
        rebuilding a cached tree spends tokens unseen."""
        turns = [turn(f't{i}', 3) for i in range(4)]
        dropped = turn('d', 3)
        dropped.dropped = 'the display-only command /context'
        source = FakeSource([*turns[:2], dropped, *turns[2:]])
        payload, stats = pipeline.compact(self.agent(source), [], Reporter(Store(self.root / 'state/agents/a')))
        self.assertEqual(source.calls, 4)  # two summarized turns of three leaves each; nothing for the dropped one
        self.assertEqual(sorted(source.rendered), ['t0', 't1', 't2', 't3'])
        self.assertEqual([len(source.rendered[f't{i}']) for i in range(4)], [1, 1, 3, 3])
        self.assertIsInstance(source.rendered['t0'][0], Node)
        self.assertEqual(payload['count'], 8)
        self.assertEqual((stats['turns'], stats['summarized'], stats['dropped_turns']), (4, 2, 1))
        self.assertLess(stats['tokens_after'], stats['tokens_before'])
        source.calls = 0
        pipeline.compact(self.agent(source), [], Reporter(Store(self.root / 'state/agents/a')))
        self.assertEqual(source.calls, 0)

    def test_messages_nothing_has_answered_yet_stay_whole_whatever_the_budget(self):
        """A steer that arrived after the newest turn's last reply is what the agent still has to answer: summarized
        into its turn (k=0 or a tight budget, COMPACTION-13), the agent goes on as if nothing was asked."""
        def newest(*kinds):
            return Turn('tn', leaf('tn-prompt', 5, 'user_text'),
                        [leaf(f'tn-{i}-{kind}', 100, kind) for i, kind in enumerate(kinds)])
        for scheduler in ('last_k_raw', 'uniform', 'proportional', 'recency_boosted'):
            for case, kinds, whole in (
                    ('unanswered steer', ('text', 'tool_use', 'tool_result', 'user_text'), ['tn-3-user_text']),
                    ('two unanswered', ('text', 'tool_use', 'user_text', 'user_text'),
                     ['tn-2-user_text', 'tn-3-user_text']),
                    ('answered steer', ('text', 'user_text', 'text', 'tool_use'), []),
                    ('only steers', ('user_text', 'user_text'), ['tn-0-user_text', 'tn-1-user_text'])):
                with self.subTest(scheduler=scheduler, case=case):
                    older = turn('t0', 3)
                    older.leaves.append(leaf('t0-steer', 100, 'user_text'))  # not the newest turn: summarized
                    source = FakeSource([older, newest(*kinds)])
                    agent = self.agent(source, config.Schedule(scheduler, 0, 0))
                    pipeline.compact(agent, [], Reporter(Store(self.root / 'state/agents/a')))
                    rendered = source.rendered['tn']
                    kept = [entry.preview for entry in rendered if isinstance(entry, Leaf)]
                    if not whole:  # nothing kept whole: the turn is one summary at this budget
                        self.assertEqual(kept, [])
                    self.assertEqual([getattr(e, 'preview', 'a summary') for e in rendered[len(rendered) - len(whole):]]
                                     if whole else [], whole)
                    if len(kinds) - len(whole) > 1:  # what was answered is still summarized at this budget
                        self.assertIsInstance(rendered[0], Node)
                        # --plan reads the same shorter turn, so it finds the tree this compaction built
                        rows = pipeline.plan(source.turns(), config.Schedule(scheduler, 0, 0),
                                             Store(self.root / 'state/agents/a'))
                        self.assertEqual((rows[-1]['has_tree'], rows[-1]['needs_tree']), (True, True))
                    self.assertNotIn('t0-steer', [e.preview for e in source.rendered['t0'] if isinstance(e, Leaf)])

    def test_omitted_content_counts_before_compaction_and_never_after(self):
        """tokens_after stands in for the agent's context on the dashboard after a compaction; counting the omitted
        thinking there would overstate it, plausibly."""
        turns = [turn(f't{i}', 3) for i in range(3)]
        for t in turns:
            t.omitted = 1000
        payload, stats = pipeline.compact(self.agent(FakeSource(turns)), [], Reporter(Store(self.root / 'state/agents/a')))
        self.assertEqual(stats['tokens_before'], 3 * (5 + 300 + 1000))
        self.assertLess(stats['tokens_after'], 3 * (5 + 300))


def spans(instruction):
    """The turns a summary run was asked for, as (first, last)."""
    return tuple(map(int, re.search(r'turns (\d+)–(\d+)', instruction).groups()))


def built_before(directory):
    """Write the span summaries under an agent's directory as a GOAT before turns were regrouped did: without the mark
    of how the turns were counted (levels.GROUPING)."""
    for path in Path(directory).glob('compaction/summaries/*.json'):
        record = json.loads(path.read_text())
        record.pop('grouping', None)
        path.write_text(json.dumps(record))


class LevelsTest(AgentTest):
    def compact(self, source):
        store = Store(self.root / 'state/agents/a')
        store.mark_turn_end('all')
        settings = config.Settings(True, config.Schedule('last_k_raw', 0, 2), FAST)
        agent = pipeline.Agent(self.root, self.root / 'state/agents/a', 'fake', settings, source)
        return pipeline.compact(agent, [], Reporter(store))

    def test_a_summary_is_used_once_100_turns_follow_it_and_a_higher_one_once_its_ten_children_are(self):
        """Which turns become span summaries: an off-by-one swaps the newest turns for a summary, or leaves a level
        unused, with nothing to show for it but a worse context."""
        hundreds = lambda first, count: [f'1-{first + 100 * b}-{first + 100 * b + 99}' for b in range(count)]
        for completed, expected in ((199, []), (200, ['1-1-100']), (276, ['1-1-100']), (838, hundreds(1, 7)),
                                    (1099, hundreds(1, 9)), (1100, ['2-1-1000']),
                                    (19000, ['3-1-10000', *[f'2-{1000 * b + 1}-{1000 * b + 1000}' for b in range(10, 18)],
                                             *hundreds(18001, 9)])):
            with self.subTest(completed=completed):
                self.assertEqual([span.key for span in levels.layout(completed)], expected)

    def test_a_conversion_stopped_after_any_write_ends_where_an_uninterrupted_one_does(self):
        """mv2 update stops waiting at its deadline, so a large agent's conversion is cut off part-way, and it runs once
        and records itself done: a restart that ended anywhere else would be wrong for good, and silently."""
        regroup = compaction('engine.regroup')
        old = [turn(f't{i}', 2) for i in range(450)]
        for i in (50, 51, 99):
            old[i] = Turn(f't{i}', old[i].prompt, [])
        old[52] = Turn('t52', old[52].prompt, [old[52].leaves[0], leaf('f52', 5, 'user_text'), old[52].leaves[1]])
        self.compact(FakeSource(old))
        built_before(self.root / 'state/agents/a')
        template = self.root / 'template'
        shutil.copytree(self.root / 'state/agents/a', template)

        def batch(first, count, leaves):
            prompts = Leaf('user_text', tuple(f't{i}' for i in range(first, first + count)), 5 * count, '', {})
            return Turn(f't{first}', prompts, list(leaves), pieces=count)
        new = [*old[:50], batch(50, 3, old[52].leaves[:1]), Turn('f52', old[52].leaves[1], old[52].leaves[2:], pieces=0),
               *old[53:99], batch(99, 2, old[100].leaves), *old[101:]]

        def fresh():
            directory = self.root / 'state/agents/a'
            shutil.rmtree(directory)
            shutil.copytree(template, directory)
            return Store(directory)

        def state(store):  # everything the conversion leaves, but when it ran and the backup's name
            found = {}
            for path in sorted(store.directory.rglob('*.json')):
                if 'regroup-backup' in path.parts:
                    continue
                value = json.loads(path.read_text())
                for key in ('at', 'backup', 'regrouped'):
                    value.pop(key, None) if isinstance(value, dict) else None
                found[str(path.relative_to(store.directory))] = value
            return found
        regroup.convert(fresh(), new)
        expected = state(Store(self.root / 'state/agents/a'))
        self.assertTrue(json.loads((self.root / 'state/agents/a/compaction/regroup.json').read_text())['done'])
        writes, stops = [0], 0
        for stop in range(1, 1000):
            store = fresh()
            writes[0] = 0

            def counted(function):
                def call(*args, **kwargs):
                    result = function(*args, **kwargs)
                    writes[0] += 1
                    if writes[0] == stop:
                        raise KeyboardInterrupt
                    return result
                return call
            try:
                with patch.object(regroup, 'write', counted(regroup.write)), \
                        patch('shutil.copy2', counted(shutil.copy2)), patch('shutil.copytree', counted(shutil.copytree)), \
                        patch('shutil.rmtree', counted(shutil.rmtree)), patch('os.replace', counted(os.replace)), \
                        patch.object(Path, 'unlink', counted(Path.unlink)):
                    regroup.convert(store, new)
            except KeyboardInterrupt:
                stops += 1
                regroup.convert(store, new)  # the next use (or the next update) goes on
                with self.subTest(stopped_after=stop):
                    self.assertEqual(state(store), expected)
                continue
            break  # no write left to stop after
        self.assertGreater(stops, 10)

    def test_summaries_built_before_turns_were_regrouped_carry_over_once_and_nothing_is_built_again(self):
        """mv2 now groups prompts Claude answered together as one turn and a hidden firing as its own. The user
        (2026-12-31): nothing built is built again. A batch's reply tree moves to the batch's turn, block summaries keep
        their text with the range their turns have now (one that split a batch ends before it), later ones go on from
        there, and it happens once. Counting wrong would deliver a summary for other turns, or rebuild them all."""
        regroup = compaction('engine.regroup')
        old = [turn(f't{i}', 2) for i in range(1150)]
        for i in (50, 51, 99):  # all but a batch's last prompt were turns with nothing to summarize
            old[i] = Turn(f't{i}', old[i].prompt, [])
        # A hidden firing was part of the turn it came in: its prompt row a leaf there. One came in a batch's last turn.
        old[500] = Turn('t500', old[500].prompt, [old[500].leaves[0], leaf('f500', 5, 'user_text'), old[500].leaves[1]])
        old[52] = Turn('t52', old[52].prompt, [old[52].leaves[0], leaf('f52', 5, 'user_text'), old[52].leaves[1]])
        source = FakeSource(old)
        self.compact(source)
        merges, built = source.calls, len(source.summary_calls)
        self.assertEqual(built, 11)  # ten 100-turn summaries and the one of turns 1-1000
        store = Store(self.root / 'state/agents/a')
        built_before(self.root / 'state/agents/a')

        def batch(first, count, leaves=None):  # Claude answered these prompts together: one turn, the last one's reply
            prompts = Leaf('user_text', tuple(f't{i}' for i in range(first, first + count)), 5 * count, '',
                           {'parts': [{'text': f't{i}'} for i in range(first, first + count)]})
            return Turn(f't{first}', prompts, list(old[first + count - 1].leaves if leaves is None else leaves),
                        pieces=count)
        new = [*old[:50], batch(50, 3, old[52].leaves[:1]), Turn('f52', old[52].leaves[1], old[52].leaves[2:], pieces=0),
               *old[53:99], batch(99, 2), *old[101:500],
               Turn('t500', old[500].prompt, old[500].leaves[:1]),
               Turn('f500', old[500].leaves[1], old[500].leaves[2:], pieces=0), *old[501:]]
        original = json.loads((store.summaries / '2-1-1000.json').read_text())['text']
        saved, calls = levels.Cache.saved, []

        def stopping(cache, span, record):  # stopped part-way, as an update's deadline may leave it
            calls.append(span)
            if len(calls) == 3:
                raise KeyboardInterrupt
            return saved(cache, span, record)
        with patch.object(levels.Cache, 'saved', stopping), self.assertRaises(KeyboardInterrupt):
            regroup.convert(store, new)
        self.assertFalse(regroup.done(store))
        stopped = json.loads((store.directory / 'regroup.json').read_text())['inside']
        done = regroup.convert(store, new)  # starts again from what it saved
        self.assertEqual((done['trees'], done['summaries'], done['before'], done['turns']), (2, 11, 1150, 1147))
        # Their trees are built: each stays part of its turn, which still fits, and a first run (the batch's tree not
        # moved yet) decides as a restarted one does.
        self.assertEqual((stopped, done['inside']), (['f52', 'f500'], ['f52', 'f500']))
        # The record names the plugin API version it converted under, read from the public API (1.28 marks it).
        self.assertEqual(json.loads((store.directory / 'regroup.json').read_text())['api'],
                         '.'.join(str(part) for part in api.VERSION))
        self.assertEqual(json.loads((store.summaries / '2-1-997.json').read_text())['text'], original)
        self.assertIsNone(regroup.convert(store, new))  # once
        # Another process finished it while this one waited for the lock: nothing is converted twice.
        record = (store.directory / 'regroup.json').read_text()
        (store.directory / 'regroup.json').write_text(json.dumps({**json.loads(record), 'done': False}))
        lock = store.regroup_lock

        def finished_meanwhile():
            (store.directory / 'regroup.json').write_text(record)
            return lock()
        with patch.object(store, 'regroup_lock', finished_meanwhile), \
                patch.object(regroup, '_convert', side_effect=AssertionError('converted twice')):
            self.assertIsNone(regroup.convert(store, new))
        frame = store.frame()
        keys = [span.key for span in frame.kept if span.level == 1]
        self.assertEqual(keys[:3], ['1-1-97', '1-98-197', '1-198-297'])  # the batch at 100-101 goes to the second
        self.assertEqual(([span.key for span in levels.layout(1147, frame)], frame.origin), (['2-1-997'], 997))
        self.assertEqual(levels.layout(1147 + 102, frame)[-1].key, '1-998-1097')  # the grid goes on from there
        self.assertEqual([span.key for span in levels.layout(2097, frame)], ['2-1-997', '2-998-1997'])  # its own levels
        # A gap in the old summaries: none after it is kept, since its place can't be told.
        self.assertEqual([span.key for span in regroup._kept({(1, (1, 100)): {}, (1, (201, 300)): {}},
                                                             list(range(1, 400)))], ['1-1-100'])
        self.assertTrue(store.load_tree(new[50]))  # t52's tree, now the batch's
        later = Turn('f2', leaf('f2', 5, 'user_text'), [leaf('f2-0')], pieces=0)  # a firing no built tree holds
        grouped = regroup.apply(store, [*new, later])
        self.assertEqual(([t.id for t in grouped].count('f500'), grouped[-1].id), (0, 'f2'))
        self.assertTrue(store.load_tree(next(t for t in grouped if t.id == 't500')))
        source = FakeSource(grouped[:-1])
        payload, _ = self.compact(source)
        self.assertEqual((source.calls, len(source.summary_calls)), (0, 0))  # nothing built again
        self.assertTrue(payload['messages'][0]['text'].startswith('Summary of turns 1–997 of this conversation:'))
        self.assertTrue((store.directory / 'regroup-backup').is_dir())
        # Undone as the docs say, after one more summary was built: the files moved back beside the converted ones, and
        # regroup.json removed. Converting again gives the same ranges and keeps the newer summary; one counted as now
        # and counted again would be delivered for turns it doesn't cover.
        now = [*grouped[:-1], *(turn(f'n{i}', 2) for i in range(102))]
        source = FakeSource(now)
        self.compact(source)
        self.assertEqual(len(source.summary_calls), 1)  # turns 998-1097
        backup = next((store.directory / 'regroup-backup').iterdir())
        for path in (backup / 'summaries').glob('*.json'):
            shutil.copy2(path, store.summaries / path.name)
        (store.directory / 'regroup.json').unlink()
        self.assertEqual(regroup.convert(store, now)['summaries'], 11)
        frame = store.frame()
        self.assertEqual(([span.key for span in frame.kept if span.level == 1][:3], frame.origin),
                         (['1-1-97', '1-98-197', '1-198-297'], 997))
        source = FakeSource(now)
        payload, _ = self.compact(source)
        self.assertEqual(len(source.summary_calls), 0)
        self.assertTrue(payload['messages'][0]['text'].startswith('Summary of turns 1–997 of this conversation:'))
        self.assertTrue(payload['messages'][1]['text'].startswith('Summary of turns 998–1097 of this conversation:'))
        # Grouped as before: nothing carried over, nothing touched.
        other = Store(self.root / 'state/agents/b')
        write(other.directory / 'properties.json', {'id': 'b', 'name': 'b', 'harness': 'fake'})
        self.assertEqual(regroup.convert(other, old[:10])['trees'], 0)
        self.assertFalse((other.directory / 'regroup-backup').exists())

    def test_the_oldest_turns_are_delivered_as_a_summary_built_once_from_their_roots(self):
        """What replaces 100 turns: their summary first, the turns after it compacted as before; a summary built
        again on every compaction would spend a model call each time, and one kept after its turns changed would
        describe another conversation."""
        source = FakeSource([turn(f't{i}', 1) for i in range(250)])
        payload, stats = self.compact(source)
        self.assertEqual(len(source.summary_calls), 1)
        parts, instruction = source.summary_calls[0]
        self.assertEqual([part.turn.id for part in parts], [f't{i}' for i in range(100)])  # nothing earlier yet
        self.assertEqual(spans(instruction), (1, 100))
        self.assertEqual(source.summaries, ['Summary of turns 1–100 of this conversation:\n\nwhat happened in turns 1-100'])
        self.assertEqual(sorted(source.rendered), sorted(f't{i}' for i in range(100, 250)))
        self.assertEqual(payload['messages'][0]['text'], source.summaries[0])
        self.assertEqual((stats['turns'], stats['span_summaries']), (250, 1))
        self.compact(source)
        self.assertEqual(len(source.summary_calls), 1)
        source._turns[5] = turn('rewritten', 1)  # the conversation's start changed (the harness's own compaction)
        self.compact(source)
        self.assertEqual(len(source.summary_calls), 2)

    def test_a_higher_summary_merges_its_children_and_each_build_sees_what_came_before_as_compact_as_it_is(self):
        """The level above: ten 100-turn summaries become one of 1,000 turns, and every build sees the earlier
        conversation at its most compact; a build that missed the earlier summaries, or saw ten where one stands,
        would write a worse summary unseen."""
        source = FakeSource([turn(f't{i}', 1) for i in range(1100)])
        self.compact(source)
        self.assertEqual([spans(instruction) for _, instruction in source.summary_calls],
                         [(100 * b + 1, 100 * b + 100) for b in range(10)] + [(1, 1000)])
        parts, _ = source.summary_calls[4]  # turns 401-500: the four summaries before, then its own 100 turns
        self.assertEqual([part.text.split('\n')[0] for part in parts[:4]],
                         [f'Summary of turns {100 * b + 1}–{100 * b + 100} of this conversation:' for b in range(4)])
        self.assertEqual([part.turn.id for part in parts[4:]], [f't{i}' for i in range(400, 500)])
        parts, _ = source.summary_calls[10]
        self.assertEqual(len(parts), 10)
        self.assertTrue(all(part.text for part in parts))
        self.assertEqual([text.split('\n')[0] for text in source.summaries],
                         ['Summary of turns 1–1000 of this conversation:'])
        source._turns += [turn(f't{i}', 1) for i in range(1100, 1200)]
        self.compact(source)
        parts, instruction = source.summary_calls[-1]
        self.assertEqual(spans(instruction), (1001, 1100))
        self.assertEqual(parts[0].text.split('\n')[0], 'Summary of turns 1–1000 of this conversation:')
        self.assertEqual([part.turn.id for part in parts[1:]], [f't{i}' for i in range(1000, 1100)])
        self.assertEqual(len(source.summaries), 2)

    def test_the_plan_and_preview_show_what_a_compaction_would_do_with_span_summaries(self):
        """--plan, the dashboard preview and the status count must plan what /compact does; planned turn by turn,
        the oldest turns would show as raw or as needing trees, and the estimate after would be wrong, unseen."""
        source = FakeSource([turn(f't{i}', 3) for i in range(250)])
        store = Store(self.root / 'state/agents/a')
        schedule_ = config.Schedule('last_k_raw', 0, 2)
        turns = pipeline.conversation(source.turns())
        rows = pipeline.plan(turns, schedule_, store, 250)
        self.assertEqual({row['summary'] for row in rows[:100]}, {'1–100'})
        self.assertTrue(all(row['needs_tree'] and not row['raw'] for row in rows[:100]))  # to build the summary
        self.assertNotIn('summary', rows[100])
        before = pipeline.preview(turns, schedule_, store, 250)
        self.assertEqual([(row['summary'], row['built']) for row in before['summaries']], [('1-1-100', False)])
        self.assertTrue(before['after_partial'])
        payload, stats = self.compact(source)
        turns = pipeline.conversation(source.turns())
        rows = pipeline.plan(turns, schedule_, store, 250)
        self.assertFalse(any(row['needs_tree'] for row in rows[:100]))  # the summary stands for them now
        after = pipeline.preview(turns, schedule_, store, 250)
        self.assertEqual([row['built'] for row in after['summaries']], [True])
        self.assertFalse(after['after_partial'])
        self.assertEqual(after['tokens_after'], stats['tokens_after'])

    def test_a_compaction_counts_the_turns_that_have_ended_not_only_those_stored_in_full(self):
        """Found live: /compact reads the history only up to the live session's last message, which leaves out the
        newest turn's end row; counting the turns stored in full there used one summary fewer, unseen."""
        source = FakeSource([turn(f't{i}', 1) for i in range(200)])
        source.completed = lambda turns, marker: turns[:-1]  # as the read that stops at the live tip sees them
        payload, stats = self.compact(source)
        self.assertEqual(stats['span_summaries'], 1)

    def test_a_summary_that_cannot_be_built_stops_the_compaction(self):
        """The user's choice: a failed summary gives up with the reason, as a failed tree does; installing the turns
        without it would quietly change what a compaction keeps."""
        source = FakeSource([turn(f't{i}', 1) for i in range(200)])
        source.summary_failures = [MergeError('failed', 'the run broke')] * (FAST.turn_retries + 1)
        with self.assertRaises(pipeline.CompactionError) as caught:
            self.compact(source)
        self.assertIn('summary of turns 1-100', str(caught.exception))
        self.assertIn('the run broke', str(caught.exception))
        self.assertIsNone(source.rendered)
        # and it counts as a failed tree would (qa-compaction): recorded, on the status line, as a failed summary
        status = Store(self.root / 'state/agents/a').status()
        self.assertIn('summary:1-1-100', status['failures'])
        self.assertEqual(compaction('command')._failed(status['failures'], counted=True),
                         {'failed_turns': 0, 'failed_summaries': 1})
        self.assertEqual(entry.line({'enabled': True, 'trees': 1, 'turns': 1, 'failed': len(status['failures'])}),
                         'trees 1/1 · 1 failed')


class SpanReviewTest(AgentTest):
    """The reviewer's repros of GOAT c7fd3bb's span summaries (goat-span-review-c7fd3bb), each failing there."""

    def agent(self, source, name='a', budget=0):
        directory = self.root / 'state/agents' / name
        write(directory / 'properties.json', {'id': name, 'name': name, 'harness': 'fake'})
        Store(directory).mark_turn_end('all')
        settings = config.Settings(True, config.Schedule('last_k_raw', budget, 0), FAST)
        return pipeline.Agent(self.root, directory, 'fake', settings, source)

    def test_a_busy_tree_never_becomes_a_prompt_only_span_summary(self):
        """A background tree build skips a turn whose lock /compact holds; taking that skip for success would build
        the span with that turn's whole response missing, and keep it."""
        turns = [turn(f't{i}', 1) for i in range(200)]
        turns[0] = turn('t0', 2)
        source = FakeSource(turns)
        agent = self.agent(source)
        build = Build(source, agent.store, agent.settings.builder, Reporter(agent.store))
        with agent.store.turn_lock('t0', 'install'):
            with self.assertRaises(levels.SummaryFailed) as caught:
                levels.Summaries(build).ensure(source.turns(), [levels.Span(1, 0)], wait=False)
        self.assertTrue(caught.exception.quiet)  # not a failure to record: the tree is on its way
        self.assertEqual(source.summary_calls, [])

    def test_a_refused_summary_goes_on_with_the_fallback_only_where_the_harness_runs_it(self):
        """Span summaries share the turns' fallback rule (build.fallback), and no test reached that path before (a
        review of 8ade2abc): a summary still refused goes on with the fallback; one the harness won't run is never asked."""
        for name, unused in (('a', None), ('b', "Model 'lenient' is not allowed")):
            with self.subTest(unused=unused):
                events = Events()
                source = FakeSource([turn(f't{i}', 1) for i in range(100)])
                source.fallback_unused = unused
                source.summary_failures = [MergeError('refused', 'no')] * 2
                models, summarize = [], source.summarize

                def recording(parts, instruction, system, builder, summarize=summarize, models=models):
                    models.append(builder.model)
                    return summarize(parts, instruction, system, builder)
                source.summarize = recording
                agent = self.agent(source, name)
                builder = config.Builder(model='strong', fallback_model='lenient', turn_retries=1, rate_limit=FAST.rate_limit)
                summaries = levels.Summaries(Build(source, agent.store, builder, Reporter(agent.store, events)))
                log = agent.store.directory / 'build.log'
                first = 'strong refused the summary of turns 1–100. Trying again (up to 1 time).'
                if unused is None:
                    summaries.ensure(source.turns(), [levels.Span(1, 0)])
                    self.assertEqual(models, ['strong', 'strong', 'lenient'])
                    self.assertIn('strong refused 2 times; continuing with lenient', log.read_text())
                    outcome = ('Turns 1–100: still refused after 1 more try; the backup model lenient takes over '
                               '(setting: harnesses.fake.builder.fallback_model).')
                else:
                    with self.assertRaises(levels.SummaryFailed) as caught:
                        summaries.ensure(source.turns(), [levels.Span(1, 0)])
                    self.assertEqual(caught.exception.reason, "strong refused it 2 times, and Model 'lenient' is not allowed")
                    self.assertEqual(models, ['strong', 'strong'])
                    self.assertIn("the fallback lenient is not used: Model 'lenient' is not allowed", log.read_text())
                    outcome = None  # the compaction's failure says it
                # A summary's notices name its turns, never as one turn (reviewer-agy).
                self.assertEqual([event['message'] for event in events.of('notice')], [first, *filter(None, [outcome])])

    def test_a_summary_is_built_again_when_its_responses_or_its_earlier_context_change(self):
        """A turn ID names its prompt row only, and a later summary is written from the earlier ones; a summary kept
        after either changed describes a conversation that is no longer there."""
        for case in ('same ID, new response', 'earlier context changed'):
            with self.subTest(case=case):
                source = FakeSource([turn(f't{i}', 1) for i in range(300)])
                agent = self.agent(source, case.replace(' ', '-').replace(',', ''))
                pipeline.compact(agent, [], Reporter(agent.store))
                self.assertEqual(len(source.summary_calls), 2)
                if case == 'same ID, new response':
                    source._turns[0].leaves = [leaf('changed-assistant-row-and-content')]
                else:
                    source._turns[0] = turn('new-first-prompt-id', 1)
                pipeline.compact(agent, [], Reporter(agent.store))
                built = [spans(instruction) for _, instruction in source.summary_calls]
                self.assertEqual((built.count((1, 100)), built.count((101, 200))), (2, 2))
                pipeline.compact(agent, [], Reporter(agent.store))  # and an unchanged conversation reuses both
                self.assertEqual(len(source.summary_calls), 4)

    def test_rate_limit_exhaustion_records_the_summary_failure_for_backoff(self):
        """Exhausted rate-limit retries are a failure of the summary like any other; escaping as a tree's failure,
        they skipped the record the background builder's hold-back reads, so it retried at every turn end."""
        source = FakeSource([turn(f't{i}', 1) for i in range(200)])
        source.summary_failures = [MergeError('rate_limit', 'provider busy')]
        agent = self.agent(source)
        agent.settings = replace(agent.settings, builder=replace(agent.settings.builder,
                                 rate_limit=config.RateLimit(retries=0, first=0.01, multiplier=1, maximum=0.01)))
        with patch.object(entry, '_agent', return_value=agent):
            self.assertEqual(entry.worker(str(agent.directory)), 0)
        self.assertIn(levels.Span(1, 0).id, agent.store.status().get('failures', {}))

    def test_build_also_builds_the_tail_trees_the_summaries_cost_makes_the_plan_need(self):
        """A summary's size is unknown until it is built and comes off the budget; --build planned the trees before
        it and reported success while /compact still had trees to build."""
        source = FakeSource([turn(f't{i}', 1 if i < 100 else 2, tokens=10) for i in range(200)])
        source.summarize = lambda *args: '<summary>' + 'z' * 4000 + '</summary>'
        agent = self.agent(source, budget=2500)
        command = compaction('command')
        mv = SimpleNamespace(universe=lambda root: SimpleNamespace(path=root), access=lambda root=None: 'act',
                             statusline=SimpleNamespace(write=lambda *args: None))
        with patch.object(command, 'find_agent', return_value=agent), patch.object(command.support, 'MV', mv):
            result = command.run(self.root, agent='a', build=True, plan=True)
        self.assertTrue(result['ok'], result)
        self.assertEqual(result['trees_missing'], 0)

    def test_a_summary_another_builder_published_while_this_one_waited_for_its_lock_is_used(self):
        """Recheck of ccd513e: a builder that found no summary must look again on disk once it holds the span's lock;
        reusing its earlier miss, it built (and paid for) the same unchanged summary a second time."""
        source = FakeSource([turn(f't{i}', 1) for i in range(200)])
        agent = self.agent(source)
        store = agent.store
        acquire, published = store.summary_lock, []

        def lock(key, purpose):
            if not published:  # another builder publishes this summary just before this one takes the lock
                published.append(key)
                peer = Build(source, Store(agent.directory), agent.settings.builder, Reporter(store))
                levels.Summaries(peer).ensure(source.turns(), [levels.Span(1, 0)])
            return acquire(key, purpose)
        with patch.object(store, 'summary_lock', side_effect=lock):
            levels.Summaries(Build(source, store, agent.settings.builder, Reporter(store))).ensure(
                source.turns(), [levels.Span(1, 0)])
        self.assertEqual(len(source.summary_calls), 1)

    def test_a_summary_is_built_again_when_a_turns_text_changes_at_the_same_size(self):
        """Recheck of ccd513e: a rewritten row keeps its ID and can keep its estimated size, so only its text tells
        the summary built from it apart from the conversation now."""
        source = FakeSource([turn(f't{i}', 1) for i in range(200)])
        agent = self.agent(source)
        pipeline.compact(agent, [], Reporter(agent.store))
        rewritten = source._turns[0].leaves[0]
        rewritten.content['text'] = 'X' * len(rewritten.content['text'])
        pipeline.compact(agent, [], Reporter(agent.store))
        self.assertEqual(len(source.summary_calls), 2)

    def test_a_failure_never_outlives_a_later_builders_success(self):
        """Final recheck of 9fab02a: a failure recorded after the span's lock was released could land after a later
        builder published the summary and cleared its failure, so a good summary stayed counted as failed."""
        source = FakeSource([turn(f't{i}', 1) for i in range(200)])
        source.summary_failures = [MergeError('failed', 'earlier attempt broke')] * (FAST.turn_retries + 1)
        agent = self.agent(source)
        store = agent.store
        acquire, published = store.summary_lock, []

        def lock(key, purpose):  # a peer builds the summary right after the failed builder releases the lock
            held = acquire(key, purpose)

            @contextmanager
            def then_a_peer():
                try:
                    with held:
                        yield held
                except levels.SummaryFailed:
                    if not published:
                        published.append(key)
                        peer = Build(source, Store(agent.directory), agent.settings.builder, Reporter(store))
                        levels.Summaries(peer).ensure(source.turns(), [levels.Span(1, 0)])
                    raise
            return then_a_peer() if held is not None else None
        with patch.object(store, 'summary_lock', side_effect=lock), self.assertRaises(levels.SummaryFailed):
            levels.Summaries(Build(source, store, agent.settings.builder, Reporter(store))).ensure(
                source.turns(), [levels.Span(1, 0)])
        self.assertEqual(published, ['1-1-100'])
        self.assertIsNotNone(levels.Cache(store).record(source.turns(), levels.Span(1, 0)))
        self.assertNotIn(levels.Span(1, 0).id, store.status().get('failures', {}))

    def test_a_damaged_summary_record_never_breaks_planning(self):
        """A summary's stored record is a cache; one missing its size, or with a size of the wrong type, raised in
        every plan and dashboard preview. Its size now comes from its text."""
        for damage in ('missing', 'a string'):
            with self.subTest(size=damage):
                source = FakeSource([turn(f't{i}', 1) for i in range(200)])
                agent = self.agent(source, damage.replace(' ', '-'))
                pipeline.compact(agent, [], Reporter(agent.store))
                path = agent.store.summaries / '1-1-100.json'
                record = json.loads(path.read_text())
                if damage == 'missing':
                    del record['tokens']
                else:
                    record['tokens'] = 'many'
                path.write_text(json.dumps(record))
                rows = pipeline.summary_plan(pipeline.conversation(source.turns()), 200, agent.store)
                self.assertTrue(rows[0]['built'])
                self.assertIsInstance(rows[0]['tokens'], int)


class EntryPointTest(AgentTest):
    def setUp(self):
        super().setUp()
        self.directory = self.root / 'state/agents/a'

    def patched(self, source, enabled=True, background=True, builder=None):
        settings = config.Settings(enabled, config.Schedule('last_k_raw', 0, 1),
                                   builder or config.Builder(background=background, rate_limit=FAST.rate_limit))
        agent = pipeline.Agent(self.root, self.directory, 'fake', settings, source)
        return patch.object(entry, '_agent', return_value=agent)

    def test_the_background_builder_builds_a_summary_once_it_is_usable_and_holds_back_one_that_failed(self):
        """The background builder readies summaries before /compact needs them (turn 800 ends: turns 601-700 are
        built); one that failed is left for a while rather than retried at every turn end, which would spend a model
        call each time, unseen."""
        source = FakeSource([turn(f't{i}', 1) for i in range(300)])
        Store(self.directory).mark_turn_end('all')
        with self.patched(source):
            self.assertEqual(entry.worker(str(self.directory)), 0)
        self.assertEqual([spans(instruction) for _, instruction in source.summary_calls], [(1, 100), (101, 200)])
        source._turns.append(turn('t300', 1))
        source.summary_failures = [MergeError('failed', 'the run broke')] * (FAST.turn_retries + 1)
        with self.patched(source):
            self.assertEqual(entry.worker(str(self.directory)), 0)  # 301 turns: nothing new is usable
            source._turns += [turn(f't{i}', 1) for i in range(301, 400)]  # 400 turns: turns 201-300 are
            self.assertEqual(entry.worker(str(self.directory)), 0)
            self.assertEqual(len(source.summary_calls), 2 + FAST.turn_retries + 1)
            status = Store(self.directory).status()
            self.assertIn('the run broke', status['failures']['summary:1-201-300']['reason'])
            self.assertEqual(levels.named('summary:1-201-300'), 'summary of turns 201-300')  # as failure lists name it
            self.assertEqual(status['errors'][-1]['where'], 'summary of turns 201-300')  # not "turn summary:"
            self.assertEqual(compaction('command')._failed(status['failures'], counted=True),
                             {'failed_turns': 0, 'failed_summaries': 1})  # not "1 failed turns"
            self.assertEqual(entry.worker(str(self.directory)), 0)  # within the retry wait: left alone
            self.assertEqual(len(source.summary_calls), 2 + FAST.turn_retries + 1)

    def test_the_background_builder_builds_a_span_that_became_usable_while_it_ran(self):
        """A turn that ends while the builder runs finds it running and leaves it the work; a builder that stopped
        after one pass left that turn's span (and tree) until the next turn end (qa-compaction: span 19-20, usable
        at turn 22, built after turn 23)."""
        source = FakeSource([turn(f't{i}', 1) for i in range(200)])
        source.completed = source.ended = lambda turns, marker: turns  # every turn read has ended, and is stored
        Store(self.directory).mark_turn_end('first')
        write_summary = source.summarize

        def summarize(*args):
            if len(source._turns) == 200:  # 100 turns end while the first summary is written
                source._turns += [turn(f't{i}', 1) for i in range(200, 300)]
                Store(self.directory).mark_turn_end('later')
            return write_summary(*args)
        source.summarize = summarize
        with self.patched(source):
            self.assertEqual(entry.worker(str(self.directory)), 0)
        self.assertEqual([spans(instruction) for _, instruction in source.summary_calls], [(1, 100), (101, 200)])

    def guard(self, stdin='{}'):
        """The guard's exit code and what it printed, run as the agent's session runs it."""
        with patch.dict(os.environ, {'MV2_AGENT_DIR': str(self.directory)}), patch('sys.stderr', new=io.StringIO()) as err:
            return entry.guard(stdin), err.getvalue()

    def test_compaction_off_or_unconverted_hands_its_compaction_to_the_harness_and_unusable_settings_fail_it(self):
        """COMPACTION-1: off or unconverted settings make /compact the harness's own at once (install says unavailable,
        the guard allows), while on, settings it can't run a compaction with included, the compaction fails and the
        guard refuses (the user's rule, 2026-11-13: never the harness's own compaction while compaction is on); a wrong
        answer leaves the agent unable to compact, or lets Claude's compaction run over ours."""
        events = Events()
        with patch.object(entry, '_agent', side_effect=config.Unusable("model 'sonnet': not allowed")):
            self.assertEqual(entry.install(str(self.directory), {'trigger': 'auto'}, events), 1)
            self.assertEqual([event['event'] for event in events.items], ['failed'])
            self.assertIn("model 'sonnet': not allowed", events.items[0]['message'])
            code, err = self.guard(json.dumps({'trigger': 'auto'}))
            self.assertEqual(code, 2)
            self.assertIn("model 'sonnet': not allowed", err)
        unconverted = config.NotConverted(config.NOT_CONVERTED)
        cases = [('off', self.patched(FakeSource([turn('t0', 3)]), enabled=False),
                  'compaction is off for the fake harness in this universe'),
                 ('unconverted', patch.object(entry, '_agent', side_effect=unconverted), config.NOT_CONVERTED)]
        for name, patched, reason in cases:
            with self.subTest(name):
                if name == 'unconverted':  # the guard finds it on disk, before it reads any settings
                    (self.root / config.SETTINGS).unlink(missing_ok=True)
                    write(self.root / 'compaction.json', {'enabled': True})
                events = Events()
                with patched:
                    self.assertEqual(entry.install(str(self.directory), {'trigger': 'manual'}, events), 0)
                    self.assertEqual(events.items, [{'event': 'unavailable', 'message': reason}])
                    code, err = self.guard(json.dumps({'trigger': 'manual'}))
                    self.assertEqual(code, 0)
                    self.assertIn(reason, err)
        # Unconverted, the status says off with the reason (the status line drops the item).
        with patch.object(entry, '_agent', side_effect=unconverted), patch('sys.stdout', new=io.StringIO()) as out:
            self.assertEqual(entry.main(['status', '--agent-dir', str(self.directory)]), 0)
        self.assertEqual(json.loads(out.getvalue()), {'event': 'status', 'enabled': False, 'problem': config.NOT_CONVERTED})
        # Converted and on, but the hook did not install: the guard refuses the harness's own compaction, an
        # unreadable request included. A subagent's own compaction is always the harness's.
        write(self.root / config.SETTINGS, {'schema': 2})
        with self.patched(FakeSource([turn('t0', 3)])):
            self.assertEqual(self.guard(json.dumps({'trigger': 'manual'}))[0], 2)
            self.assertEqual(self.guard('not json')[0], 2)
            self.assertEqual(self.guard(json.dumps({'trigger': 'auto', 'agent_id': 'sub'}))[0], 0)
        self.assertEqual(entry.guard(json.dumps({'agent_id': 'a1'})), 0)

    def test_install_applies_the_commands_arguments_to_this_compaction_only(self):
        """/compact's arguments apply to that compaction only; saving them would change every later compaction
        unseen."""
        events = Events()
        with self.patched(FakeSource([turn('t0', 3), turn('t1', 2)])):
            request = {'trigger': 'manual', 'instructions': 'proportional 100'}
            self.assertEqual(entry.install(str(self.directory), request, events), 0)
        stats = events.items[-1]['stats']
        self.assertEqual((stats['scheduler'], stats['scheduler_from']),
                         ({'scheduler': 'proportional', 'budget': 100}, 'arguments'))
        self.assertFalse((self.directory / 'compaction/config.json').exists())  # nothing saved
        events = Events()
        with self.patched(FakeSource([turn('t0', 3), turn('t1', 2)])):
            self.assertEqual(entry.install(str(self.directory), {'trigger': 'manual'}, events), 0)
        self.assertEqual(events.items[-1]['stats']['scheduler_from'], 'universe')

    def test_install_fails_with_a_message_instead_of_a_partial_result(self):
        """A compaction that cannot finish (a turn without its tree, a turn the model refuses, nothing read, arguments it
        does not understand, a crash, another compaction running) says why, installs nothing and leaves no lock; a
        partial install replaces the live conversation with less of it, and a refused turn is never kept raw instead
        (the user, 2026-12-06)."""
        def two():
            return [turn('t0', 3), turn('t1', 2)]
        crashing = FakeSource(two())
        crashing.render = lambda *args: 1 / 0
        cases = [('a turn without its tree', FakeSource(two(), [MergeError('usage_limit', 'limit reached')]), {},
                  'Could not build 1 summary tree', 1),
                 ('a turn the model refuses', FakeSource(two(), [MergeError('refused', 'no')] * 8), {},
                  'refused it 4 times, and no backup model is set', 4),
                 ('nothing to compact', FakeSource([]), {}, 'no conversation', 0),
                 ('arguments it does not understand', FakeSource(two()), {'instructions': 'keep the plan'},
                  "unknown argument 'keep'", 0),
                 ('arguments its scheduler does not take', FakeSource(two()), {'instructions': 'proportional k=3'},
                  'does not take k', 0),
                 ('a crash', crashing, {}, 'unexpected error', None),
                 ('another compaction running', FakeSource(two()), {}, 'already running', 0)]
        for name, source, request, expected, calls in cases:
            with self.subTest(name):
                events = Events()
                held = Store(self.directory).install_lock() if name == 'another compaction running' else None
                with self.patched(source):
                    self.assertEqual(entry.install(str(self.directory), request, events), 1)
                if held:
                    held.release()
                self.assertEqual(events.items[-1]['event'], 'failed')
                self.assertIn(expected, events.items[-1]['message'])
                self.assertFalse(events.of('message'))
                self.assertIsNone(source.rendered)
                if calls is not None:
                    self.assertEqual(source.calls, calls)
                lock = Store(self.directory).install_lock()
                self.assertIsNotNone(lock)  # no lock was left behind
                lock.release()
        self.assertIn('ZeroDivisionError', (self.directory / 'compaction/build.log').read_text())

    def test_a_compaction_shows_a_refused_turn_as_its_first_refusal_and_its_outcome_only(self):
        """What a session shows of one compaction: the hook (compaction.ts) shows notices, log lines and every error but
        a refusal, so a line added on any of them shows per try; qa-compaction saw seven lines for one refused turn in a
        live /compact while the notice test passed. Every try stays in build.log."""
        def shown(events):  # as compaction.ts's install() shows them
            return [e['message'] for e in events.items if e['event'] in ('notice', 'log')
                    or e['event'] == 'error' and e['kind'] != 'refused']
        first = 'strong refused the summary of turn 1 of 2. Trying again (up to 3 times).'
        cases = [('the backup takes over', 'lenient', 0, [first, 'Turn 1: still refused after 3 more tries; the backup model '
                                                          'lenient takes over (setting: harnesses.fake.builder.fallback_model).']),
                 ('no backup', False, 1, [first])]
        for name, fallback, code, refusals in cases:
            with self.subTest(name):
                events = Events()  # each case its own turns: the first one's trees are kept
                source = FakeSource([turn(f'{name[0]}0', 3), turn(f'{name[0]}1', 2)], [MergeError('refused', 'no')] * 4)
                builder = config.Builder(model='strong', fallback_model=fallback, background=False, rate_limit=FAST.rate_limit)
                with self.patched(source, builder=builder):
                    self.assertEqual(entry.install(str(self.directory), {'trigger': 'manual'}, events), code)
                self.assertEqual([line for line in shown(events) if 'refused' in line], refusals)
                if code:  # the failure says why, once
                    self.assertIn('strong refused it 4 times, and no backup model is set', events.items[-1]['message'])
        self.assertEqual((self.directory / 'compaction/build.log').read_text().count('0: refused: no'), 8)

    def test_status_counts_completed_turns_with_their_tree_and_the_item_shows_it(self):
        """"trees N/M" counts completed turns and those with their tree (one leaf is its own, none needs none), the item
        keeps "/compact failed" until a compaction succeeds, and off shows nothing; a wrong count still looks
        plausible (c492be5, b3d70dc)."""
        item = self.directory / 'status-items' / 'compaction.txt'
        with self.patched(FakeSource([turn('u0', 3), turn('u1', 3)])):
            entry.status(entry._agent(str(self.directory)), Events(), marker='all')
            self.assertEqual(item.read_text(), 'trees 0/2\n')
            # A compaction that fails says so until one succeeds.
            self.assertEqual(entry.install(str(self.directory), {'instructions': 'keep the plan'}, Events()), 1)
            # (no turn end recorded here, so the newest turn does not count yet)
            self.assertEqual(item.read_text(), 'trees 0/1 · /compact failed\n')
            self.assertEqual(entry.install(str(self.directory), {'trigger': 'manual'}, Events()), 0)
            self.assertNotIn('/compact failed', item.read_text())
        events = Events()
        with self.patched(FakeSource([turn('t0', 3), turn('t1', 3), turn('t2', 3)])):
            # No turn end recorded: the newest turn may still be running and does not count.
            entry.status(entry._agent(str(self.directory)), events)
            first = turn('t0', 3)
            Store(self.directory).save_tree(first, Node(0, first.leaves, 'built', 2))
            Store(self.directory).set_failure('t1', 'refused')
            held = Store(self.directory).worker_lock()
            entry.status(entry._agent(str(self.directory)), events, marker='all')  # every turn has ended
            held.release()
        self.assertEqual([{key: event[key] for key in ('enabled', 'trees', 'turns', 'missing', 'building', 'failed')}
                          for event in events.of('status')],
                         [{'enabled': True, 'trees': 0, 'turns': 2, 'missing': 2, 'building': False, 'failed': 0},
                          {'enabled': True, 'trees': 1, 'turns': 3, 'missing': 1, 'building': True, 'failed': 1}])
        # A turn of one leaf is its own tree, and one with none needs no tree.
        single = Turn('s', leaf('s-prompt', 5, 'user_text'), [leaf('s-0')])
        empty = Turn('e', leaf('e-prompt', 5, 'user_text'), [])
        with self.patched(FakeSource([single, empty, turn('t9', 3)])):
            entry.status(entry._agent(str(self.directory)), events, marker='all')
        self.assertEqual((events.items[-1]['trees'], events.items[-1]['turns']), (2, 3))
        with self.patched(FakeSource([turn('t0', 3)]), enabled=False):
            entry.status(entry._agent(str(self.directory)), events)
        # Off: no counts ("trees N/M" has one meaning, and there is nothing to count it over), and no item.
        self.assertEqual(events.items[-1], {'event': 'status', 'enabled': False, 'building': False, 'failed': 1})
        self.assertFalse(item.exists())

    def test_the_turn_end_call_never_reads_the_conversation_nor_waits_for_a_status_being_written(self):
        """The harness waits for this call at every turn end, under a time limit (15 s for Claude): reading a large
        transcript there timed it out, reported as a failed build, while the builder it had just started ran on; and
        waiting for the publishing lock, which a full status holds while it reads, would wait on that read all the
        same. It gives the harness the last counts learned and leaves the status-line item to settle."""
        entered, release = threading.Event(), threading.Event()

        class Slow(FakeSource):  # a full status's read, until released
            def turns(self, live=None, patient=True):
                entered.set()
                release.wait(10)
                return super().turns(live)
        source = Slow([turn('t0', 3)])
        item = self.directory / 'status-items' / 'compaction.txt'
        with self.patched(source) as opened, patch.object(entry.subprocess, 'Popen'):
            Store(self.directory).set_counts({'trees': 4, 'turns': 5, 'missing': 1})
            full = threading.Thread(target=entry.status, args=(opened.return_value, lambda event: None))
            full.start()
            self.assertTrue(entered.wait(5))
            events = Events()
            source.turns = lambda live=None, patient=True: self.fail('the turn-end call read the conversation')
            try:
                done = threading.Thread(target=entry.background, args=(str(self.directory), '2', events))
                done.start()
                done.join(2)
                self.assertFalse(done.is_alive(), 'the turn-end call waited for the full status')
            finally:
                release.set()
                full.join(10)
        facts = events.of('status')[-1]
        self.assertEqual((facts['trees'], facts['turns'], facts['building']), (4, 5, True))
        self.assertFalse(full.is_alive())

    def test_a_status_learned_while_on_never_restores_an_item_cleared_after_compaction_went_off(self):
        """The reviewer's recheck of 269864c: a full status still reading while compaction was turned off wrote its
        item after the off turn end had cleared it, and nothing refreshes it while off, so "trees 0/1" stayed; the
        off turn end must not wait for that read either."""
        entered, release = threading.Event(), threading.Event()

        class Slow(FakeSource):  # a full status's read, until released
            def turns(self, live=None, patient=True):
                entered.set()
                release.wait(10)
                return super().turns(live)
        with self.patched(Slow([turn('t0', 3), turn('t1', 3)])) as opened:
            on = opened.return_value
        full = threading.Thread(target=entry.status, args=(on, lambda event: None))
        full.start()
        self.assertTrue(entered.wait(5))
        try:
            configure(self.root, {'harnesses': {'fake': {'enabled': False}}})  # turned off while it reads
            with self.patched(FakeSource([turn('t0', 3)]), enabled=False), patch.object(entry.subprocess, 'Popen'):
                off = threading.Thread(target=entry.background, args=(str(self.directory), 'off', Events()))
                off.start()
                off.join(2)
                self.assertFalse(off.is_alive(), 'the off turn end waited for the read')
        finally:
            release.set()
            full.join(10)
        self.assertFalse(full.is_alive())
        item = self.directory / 'status-items' / 'compaction.txt'
        self.assertEqual(item.read_text() if item.exists() else '', '')

    def test_a_status_learned_while_the_plugin_was_on_never_restores_an_item_cleared_after_it_went_off(self):
        """The reviewer's recheck of 01774ab: the plugin turned off in plugins.json (the Claude hook then clears the
        item) mid-read: the status learned while it was on must not write it back. GOAT sees that switch through
        the API's access level."""
        from multiverse.plugins import config as switches
        entered, release = threading.Event(), threading.Event()

        class Slow(FakeSource):  # a full status's read, until released
            def turns(self, live=None, patient=True):
                entered.set()
                release.wait(10)
                return super().turns(live)
        with self.patched(Slow([turn('t0', 3), turn('t1', 3)])) as opened:
            on = opened.return_value
        full = threading.Thread(target=entry.status, args=(on, lambda event: None))
        full.start()
        self.assertTrue(entered.wait(5))
        try:
            switches.set_enabled(self.root, 'compaction', False)
            compaction('support').MV.statusline.write(self.directory, 'compaction', '')  # as the hook clears it
        finally:
            release.set()
            full.join(10)
        self.assertFalse(full.is_alive())
        item = self.directory / 'status-items' / 'compaction.txt'
        self.assertEqual(item.read_text() if item.exists() else '', '')

    def test_a_status_of_settings_that_cannot_run_never_restores_an_item_cleared_after_compaction_went_off(self):
        """The reviewer's probe on 840216f: a status for settings that can't run a compaction learned its counts before
        the item lock and wrote them without checking the switches again, so compaction turned off (harness or
        plugin) during its read had its cleared item come back, "/compact failed" shown while off."""
        from multiverse.plugins import config as switches
        item = self.directory / 'status-items' / 'compaction.txt'
        for setting in ('none', 'harness', 'plugin'):
            with self.subTest(turned_off=setting):
                switches.set_enabled(self.root, 'compaction', True)
                configure(self.root, {'harnesses': {'fake': {'enabled': True}}})
                saved = Store(self.directory)
                saved.set_counts({'trees': 1, 'turns': 2, 'missing': 1})
                saved.set_compact_failed(True)
                read, turned = Store.status, []

                def read_then_turn_off(store):
                    known = read(store)
                    if setting != 'none' and not turned:
                        turned.append(True)
                        if setting == 'harness':
                            configure(self.root, {'harnesses': {'fake': {'enabled': False}}})
                        else:
                            switches.set_enabled(self.root, 'compaction', False)
                        compaction('support').MV.statusline.write(self.directory, 'compaction', '')  # the off clear
                    return known
                with patch.object(entry, '_agent', side_effect=config.Unusable('builder model not allowed')), \
                        patch.object(Store, 'status', read_then_turn_off), patch('sys.stdout', new=io.StringIO()) as out:
                    self.assertEqual(entry.main(['status', '--agent-dir', str(self.directory)]), 0)
                printed = json.loads(out.getvalue().strip().splitlines()[-1])
                shown = item.read_text() if item.exists() else ''
                if setting == 'none':  # still on: the failure shows, with the last count
                    self.assertEqual((shown.strip(), printed['enabled']), ('trees 1/2 · /compact failed', True))
                else:  # off meanwhile: the item stays cleared and the status says off
                    self.assertEqual((shown, printed['enabled']), ('', False))

    def test_a_status_of_settings_that_cannot_run_reads_no_transcript_under_the_item_lock(self):
        """The reviewer's probe on 24eaec4: finding the agent's harness through the API lists the agent with its usage
        (which can read transcripts) and ran under the item lock, so an off turn end, which needs that lock to clear
        the item, waited behind it."""
        from multiverse.runtime import lifecycle
        configure(self.root, {'harnesses': {'fake': {'enabled': True}}})
        Store(self.directory).set_counts({'trees': 1, 'turns': 2, 'missing': 1})
        with self.patched(FakeSource(), enabled=False) as mocked:
            off = mocked.return_value
        entered, release = threading.Event(), threading.Event()

        def slow_usage(*args, **kwargs):
            entered.set()
            release.wait(10)
            return {}
        failing = threading.Thread(target=entry._cannot_run,
                                   args=(str(self.directory), config.Unusable('model not allowed'), lambda event: None))
        clearing = threading.Thread(target=entry.show, args=(off, {'enabled': False}, False))
        with patch.object(lifecycle, 'row_usage', side_effect=slow_usage):
            failing.start()
            try:
                self.assertTrue(entered.wait(3), 'the agent lookup never read usage')
                clearing.start()
                clearing.join(1)
                self.assertFalse(clearing.is_alive(), 'the off turn end waited behind a usage read under the item lock')
            finally:
                release.set()
                failing.join(5)
                if clearing.ident is not None:  # a failure before it started must show, not a join error
                    clearing.join(5)
        self.assertFalse(failing.is_alive() or clearing.is_alive())

    def test_a_builder_step_started_before_the_plugin_went_off_stops_quietly(self):
        """qa-compaction: a settle that ran after the plugin was turned off logged mv2's refusal ("compaction has no
        access here; reading transcript turns needs observe") as an error; turned off, it has nothing to do."""
        from multiverse.plugins import config as switches
        source = FakeSource([turn('t0', 3), turn('t1', 3)])
        Store(self.directory).mark_turn_end('all')
        switches.set_enabled(self.root, 'compaction', False)
        source.turns = lambda live=None, patient=True: self.fail('read the conversation while compaction is off')
        with self.patched(source), patch('sys.stderr', new=io.StringIO()) as err:
            self.assertEqual(entry.settle(str(self.directory), 'all', sleep=lambda seconds: None), 0)
            self.assertEqual(entry.worker(str(self.directory)), 0)
        self.assertEqual((err.getvalue(), source.calls), ('', 0))
        # And with the agent opened for real, as the helper does: the API refuses that once the plugin is off, so the
        # check comes first (the reviewer's probe).
        for action in (lambda: entry.settle(str(self.directory), 'all', sleep=lambda seconds: None),
                       lambda: entry.worker(str(self.directory))):
            self.assertEqual(action(), 0)

    def test_a_turn_end_with_compaction_off_clears_the_status_line_item(self):
        """With compaction off, settle writes nothing, so the turn-end call is what clears an item left from while
        it was on; a stale "trees 4/5 · building" would stay on the status line."""
        item = self.directory / 'status-items' / 'compaction.txt'
        item.parent.mkdir(parents=True, exist_ok=True)
        item.write_text('trees 4/5 · building')
        with self.patched(FakeSource([turn('t0', 3)]), enabled=False), patch.object(entry.subprocess, 'Popen') as popen:
            self.assertEqual(entry.background(str(self.directory), '3', Events()), 0)
            popen.assert_not_called()
        self.assertEqual(item.read_text() if item.exists() else '', '')

    def test_background_stores_the_turn_end_and_starts_settle_in_its_own_session(self):
        """The turn end is recorded and settle detached with the runner's exact arguments; a settle that dies with the
        hook, or fails into its detached log, is never seen (COMPACTION-3, c492be5)."""
        events = Events()
        with self.patched(FakeSource([turn('t0', 3)])), patch.object(entry.subprocess, 'Popen') as popen:
            self.assertEqual(entry.background(str(self.directory), '1234', events), 0)
            self.assertTrue(events.of('status')[-1]['building'])
            self.assertEqual(Store(self.directory).turn_end(), '1234')
            self.assertEqual(popen.call_count, 1)
            argv = popen.call_args.args[0]
            self.assertEqual(argv[argv.index('compaction') + 1:], ['settle', '--agent-dir', str(self.directory),
                                                                   '--turn-ended', '1234'])
            self.assertTrue(popen.call_args.kwargs['start_new_session'])
            self.assertEqual(popen.call_args.kwargs['stdin'], entry.subprocess.DEVNULL)
            # A builder already running: settle still writes the status once the turn is stored.
            held = Store(self.directory).worker_lock()
            self.assertEqual(entry.background(str(self.directory), '5678', events), 0)
            self.assertEqual(popen.call_count, 2)
            self.assertTrue(events.of('status')[-1]['building'])
            self.assertEqual(Store(self.directory).turn_end(), '5678')
            held.release()
        with self.patched(FakeSource([turn('t0', 3)]), background=False), patch.object(entry.subprocess, 'Popen') as popen:
            entry.background(str(self.directory), '9', events)
            self.assertEqual(popen.call_count, 1)  # settle, for the status alone
        self.assertEqual(Store(self.directory).turn_end(), '9')
        self.assertFalse(events.items[-1]['building'])
        with self.patched(FakeSource([turn('t0', 3)]), enabled=False), patch.object(entry.subprocess, 'Popen') as popen:
            entry.background(str(self.directory), '10', events)
            popen.assert_not_called()
        self.assertEqual(Store(self.directory).turn_end(), '9')  # off: nothing recorded

    def test_a_settle_never_publishes_over_a_newer_turn_ends(self):
        """4494e69: an older turn end's settle that finishes late, or runs alongside a newer one's, never puts back its
        older count; the status line would just show a stale "trees N/M"."""
        item = self.directory / 'status-items' / 'compaction.txt'
        entered, release = threading.Event(), threading.Event()
        release.set()  # nothing waits until the second part

        class Slow(FakeSource):
            def completed(self, turns, marker):
                if marker == 'm1' and not release.is_set():
                    entered.set()
                    release.wait(5)
                return turns[:{'m1': 1, 'm2': 2}.get(marker, len(turns))]

        store = Store(self.directory)
        quick = {'sleep': lambda seconds: None}
        with self.patched(Slow([turn('t0', 1), turn('t1', 1), turn('t2', 1)]), background=False), \
                patch.object(entry, 'worker') as worker:
            # The newer turn end's settle, then the older one's, late: it writes nothing and starts nothing.
            store.mark_turn_end('m2')
            entry.settle(str(self.directory), 'm2', **quick)
            self.assertEqual(item.read_text(), 'trees 2/2\n')
            entry.settle(str(self.directory), 'm1', **quick)
            worker.assert_not_called()
            self.assertEqual(item.read_text(), 'trees 2/2\n')
            self.assertEqual(store.status()['counts']['turns'], 2)
            self.assertEqual(store.turn_end(), 'm2')
            # The older one is computing its count (holding the publishing lock) when the newer turn end is recorded
            # and its settle starts: the newer one waits, then writes last.
            release.clear()
            store.mark_turn_end('m1')
            older = threading.Thread(target=entry.settle, args=(str(self.directory), 'm1'), kwargs=quick)
            older.start()
            self.assertTrue(entered.wait(5))
            store.mark_turn_end('m2')
            newer = threading.Thread(target=entry.settle, args=(str(self.directory), 'm2'), kwargs=quick)
            newer.start()
            newer.join(0.3)
            self.assertTrue(newer.is_alive())  # waiting for the older one's publication
            release.set()
            older.join(5)
            newer.join(5)
        self.assertEqual(item.read_text(), 'trees 2/2\n')
        self.assertEqual(store.status()['counts']['turns'], 2)

    def test_an_agent_removed_mid_step_is_never_recreated(self):
        """419c82c: a detached builder or a waiting settle outlived its agent, recreated its folder (which mv2 reads as
        a damaged agent) and kept calling the model."""
        directory = self.directory

        def remove():  # moved to the trash
            if directory.exists():
                shutil.rmtree(directory)

        class Removing(FakeSource):
            def merge(inner, turn, frontier, builder):
                remove()
                return super().merge(turn, frontier, builder)

        waiting = FakeSource([turn('t0', 3), turn('t1', 3)])
        waiting.still_storing = [True, True, True]
        cases = [('while its builder runs', Removing([turn('t0', 3), turn('t1', 3), turn('t2', 3)]),
                  lambda: entry.worker(str(directory)), 1),  # no model call is spent on a turn of an agent that is gone
                 ('while its settle waits', waiting,
                  lambda: entry.settle(str(directory), 'all', sleep=lambda seconds: remove()), 0)]
        for name, source, step, calls in cases:
            with self.subTest(name):
                self.make_agent()
                with self.patched(source), patch.object(entry.subprocess, 'Popen') as popen:
                    Store(directory).mark_turn_end('all')
                    self.assertEqual(step(), 0)
                    popen.assert_not_called()
                self.assertFalse(directory.exists())
                self.assertEqual(source.calls, calls)

    def test_an_agent_removed_between_the_check_and_the_write_is_not_recreated_either(self):
        """1ea57bd: the store's own "properties.json still there" check can pass just before the folder goes; mv2's
        ensure_dir, write_json and lock (API 1.10) must then refuse instead of making the folder again."""
        store = Store(self.directory)
        first = turn('t0', 3)
        shutil.rmtree(self.directory)
        with patch.object(Store, 'gone', new_callable=PropertyMock, return_value=False):
            store.log('a line')
            store.mark_turn_end('m')
            store.set_failure('t0', 'refused')
            with store.publishing():
                pass
            for work in (lambda: store.save_tree(first, Node(0, first.leaves, 'built', 2)),
                         lambda: store.worker_lock(), lambda: store.save_install({'messages': []}),
                         lambda: store.add_installed({'boundary': 'b', 'rows': []})):
                with self.assertRaises(AgentGone):
                    work()
        self.assertFalse(self.directory.exists())

    def test_nothing_writes_into_the_folder_of_an_agent_that_is_gone(self):
        """419c82c: every writer and entry point leaves a gone agent's folder gone; mv2's refusal (the race test) would
        hide a break in this layer, and the reverse."""
        with self.patched(FakeSource([turn('t0', 3), turn('t1', 3)])), patch.object(entry.subprocess, 'Popen') as popen:
            agent = entry._agent(str(self.directory))
            shutil.rmtree(self.directory)
            store = Store(self.directory)
            store.log('a line')
            store.mark_turn_end('m')
            store.set_failure('t0', 'refused')
            store.set_counts({'trees': 1, 'turns': 2})
            store.set_compact_failed(True)
            self.assertEqual(entry.status(agent, Events()), True)
            self.assertEqual(entry.background(str(self.directory), 'm', Events()), 0)
            popen.assert_not_called()  # no settle, no builder, for an agent that is gone
            self.assertEqual(entry.settle(str(self.directory), 'm', sleep=lambda seconds: None), 0)
            self.assertEqual(entry.worker(str(self.directory)), 0)
            events = Events()
            self.assertEqual(entry.install(str(self.directory), {'trigger': 'manual'}, events), 1)
            self.assertIn('no longer', events.items[-1]['message'])
            with self.assertRaises(AgentGone):
                store.save_tree(turn('t0', 3), Node(0, turn('t0', 3).leaves, 'built', 2))
        self.assertFalse(self.directory.exists())

    def test_settle_waits_for_the_turn_to_be_stored_then_writes_the_status_and_builds(self):
        """COMPACTION-3: Claude stores a turn's last rows after the Stop hooks, so settle waits for them (at most
        SETTLE_SECONDS) or the turn is counted, and built, from its first rows."""
        item = self.directory / 'status-items' / 'compaction.txt'
        source = FakeSource([turn('t0', 3), turn('t1', 3)])
        source.still_storing = [True, True]
        slept = []
        with self.patched(source), patch.object(entry, 'worker', return_value=0) as worker:
            self.assertEqual(entry.settle(str(self.directory), 'all', sleep=slept.append), 0)
            worker.assert_called_once_with(str(self.directory))
        self.assertEqual(slept, [entry.SETTLE_POLL] * 2)
        self.assertEqual(item.read_text(), 'trees 0/2 · building\n')
        self.assertEqual(Store(self.directory).status()['counts']['turns'], 2)
        # Background building off: the status alone. A turn never stored in full: waits SETTLE_SECONDS at most.
        source = FakeSource([turn('t0', 3)])
        source.still_storing = [True] * 1000
        moments = iter(range(0, 1000, 5))
        with self.patched(source, background=False), patch.object(entry, 'worker') as worker:
            self.assertEqual(entry.settle(str(self.directory), 'all', sleep=lambda seconds: None,
                                          clock=lambda: next(moments)), 0)
            worker.assert_not_called()
        self.assertEqual(item.read_text(), 'trees 0/1\n')

    def test_the_worker_builds_every_turn_the_marker_says_has_ended(self):
        """The background builder builds every completed turn but never the one still running, a dropped one or one
        that failed within the hour; each wrong one spends tokens, or builds half a turn, unseen. Done, it writes
        the status line, which otherwise said "building" until the harness's next refresh."""
        source = FakeSource([turn('t0', 3), turn('t1', 3)])
        with self.patched(source):
            Store(self.directory).mark_turn_end('all')
            self.assertEqual(entry.worker(str(self.directory)), 0)
        self.assertEqual(Store(self.directory).tree_count(), 2)
        # and the status line says it is done at once, not "building" until the harness's next refresh (qa-compaction)
        self.assertEqual((self.directory / 'status-items' / 'compaction.txt').read_text().strip(), 'trees 2/2')
        source = FakeSource([turn('u0', 3), turn('u1', 3)])
        with self.patched(source):
            Store(self.directory).mark_turn_end('newest-still-running')
            entry.worker(str(self.directory))
        self.assertTrue(Store(self.directory).tree_path('u0').exists())
        self.assertFalse(Store(self.directory).tree_path('u1').exists())
        dropped = turn('v0', 3)
        dropped.dropped = 'a command'
        with self.patched(FakeSource([dropped, turn('v1', 3)])):
            Store(self.directory).mark_turn_end('all')
            entry.worker(str(self.directory))
        self.assertFalse(Store(self.directory).tree_path('v0').exists())
        self.assertTrue(Store(self.directory).tree_path('v1').exists())
        # A turn that failed within the hour is retried by a compaction that needs it, not in the background.
        Store(self.directory).set_failure('w0', 'refused')
        with self.patched(FakeSource([turn('w0', 3), turn('w1', 3)])):
            Store(self.directory).mark_turn_end('all')
            entry.worker(str(self.directory))
        self.assertFalse(Store(self.directory).tree_path('w0').exists())
        self.assertTrue(Store(self.directory).tree_path('w1').exists())


if __name__ == '__main__':
    unittest.main()
