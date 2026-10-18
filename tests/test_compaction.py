"""Harness-neutral tree compaction: settings, schedulers, trees, builds, one compaction and its entry points.

A fake CompactionSource stands in for a harness, so these tests exercise exactly
the protocol the generic code relies on, with no model or harness process.
"""
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil
import threading
import time
import unittest
from unittest.mock import PropertyMock, patch

from compaction_support import PLUGIN, BaseTest, compaction, plugin_path
from multiverse.store import write


entry, config, pipeline, schedule = (compaction(f'engine.{name}') for name in ('actions', 'config', 'pipeline', 'schedule'))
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

    def unavailable(self):
        return None

    def check_builder(self, builder):
        if builder.options:
            raise ValueError(f'unknown fake settings: {sorted(builder.options)}')

    def turns(self):
        return [Turn(t.id, t.prompt, list(t.leaves), dropped=t.dropped, omitted=t.omitted) for t in self._turns]

    def completed(self, turns, marker):
        return turns if marker == 'all' else turns[:-1]

    def storing(self, turns, marker):
        return self.still_storing.pop(0) if self.still_storing else False

    def merge(self, turn, frontier, builder):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return Merge(0, 2, f'summary of {len(frontier)}')

    def render(self, turns, frontiers, offered, images):
        self.rendered = {t.id: frontiers[t.id] for t in turns}
        self.images = images
        messages = [{'text': getattr(entry, 'summary', None) or entry.preview} for t in turns for entry in frontiers[t.id]]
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
        agent = self.root / 'state/agents/a'
        agent.mkdir(parents=True, exist_ok=True)
        write(agent / 'properties.json', {'id': 'a', 'name': 'a', 'harness': 'fake'})


class SettingsTest(AgentTest):
    def setUp(self):
        super().setUp()
        # These start without a settings file; the template ships one.
        (self.root / config.SETTINGS).unlink(missing_ok=True)

    def test_without_a_settings_file_the_defaults_apply_and_the_plugin_switch_decides(self):
        (self.root / 'compaction.json').unlink(missing_ok=True)
        self.assertEqual(config.path(self.root), self.root / 'plugin-settings' / 'compaction.json')
        settings = config.load(self.root).for_harness('claude')
        self.assertTrue(settings.enabled)  # read only where the plugin is on
        self.assertEqual(settings.default, config.Schedule('last_k_raw', 0, 2))
        self.assertEqual((settings.builder.model, settings.builder.effort, settings.builder.options), (None, None, {}))
        built = config.load(self.root).for_harness('x', {'model': 'm', 'fallback_model': 'f', 'effort': 'e', 'own': 1}).builder
        self.assertEqual((built.model, built.fallback_model, built.effort, built.options), ('m', 'f', 'e', {'own': 1}))

    def test_an_unconverted_compaction_json_fails_closed_and_plugin_settings_win(self):
        # mv2 converts compaction.json (mv2 plugins migrate, or on first use); until then nothing reads defaults in
        # place of the real settings.
        write(self.root / 'compaction.json', {'enabled': True, 'default': {'budget': 7}})
        self.assertTrue(config.not_converted(self.root))
        self.assertEqual(config.path(self.root), self.root / 'plugin-settings' / 'compaction.json')
        with self.assertRaisesRegex(config.NotConverted, 'compaction.json has not been converted: run mv2 plugins migrate'):
            config.load(self.root)
        write(self.root / 'plugin-settings' / 'compaction.json',
              {'schema': 2, 'default': {'budget': 9}, 'harnesses': {'codex': {'enabled': False}}})
        loaded = config.load(self.root)  # compaction.json is never read
        self.assertFalse(config.not_converted(self.root))
        self.assertEqual((config.path(self.root).parent.name, loaded.schema), ('plugin-settings', 2))
        self.assertEqual((loaded.for_harness('claude').enabled, loaded.for_harness('claude').default.budget), (True, 9))
        self.assertFalse(loaded.for_harness('codex').enabled)  # one harness opted out
        write(self.root / 'plugin-settings' / 'compaction.json', {'schema': 2, 'enabled': True})
        with self.assertRaisesRegex(ValueError, 'plugins.json turns compaction on or off'):
            config.load(self.root)
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            config.parse({'schema': 3})

    def test_saving_writes_the_plugins_settings_and_never_hides_an_unconverted_file(self):
        command = compaction('command')
        command.save_settings(self.root, {'default': {'budget': 5}})
        written = json.loads((self.root / 'plugin-settings' / 'compaction.json').read_text())
        self.assertEqual(written, {'schema': 2, 'default': {'budget': 5}})
        with self.assertRaisesRegex(ValueError, 'plugins.json'):
            command.save_settings(self.root, {'enabled': True})
        write(self.root / 'compaction.json', {'enabled': True})
        (self.root / 'plugin-settings' / 'compaction.json').unlink()
        with self.assertRaisesRegex(ValueError, 'has not been converted'):
            command.save_settings(self.root, {'default': {'budget': 6}})  # it would hide compaction.json for good
        self.assertFalse((self.root / 'plugin-settings' / 'compaction.json').exists())
        self.assertIn('has not been converted', command.overview(self.root)['problem'])

    def test_the_templates_ship_the_plugins_settings_and_development_turns_it_on(self):
        ClaudeCompaction = compaction('sources.claude').ClaudeCompaction
        from multiverse.plugins import config as plugins_config
        import multiverse
        templates = Path(multiverse.__file__).resolve().parent / 'templates'
        defaults = json.loads((Path(config.__file__).resolve().parents[1] / 'defaults' / 'settings.json').read_text())
        for name, on in (('base', False), ('development', True)):
            with self.subTest(template=name):
                self.assertFalse((templates / name / config.LEGACY).exists())
                value = json.loads((templates / name / config.SETTINGS).read_text())
                self.assertEqual(value, defaults)  # the plugin's own defaults, written out
                loaded = config.parse(value)
                self.assertEqual(loaded.schema, 2)
                self.assertEqual(value['harnesses']['claude']['builder']['model'], ClaudeCompaction.builder_defaults['model'])
                self.assertEqual(plugins_config.load(templates / name).enabled.get('compaction', False), on)

    def test_each_harness_has_its_own_builder_and_may_replace_the_shared_settings(self):
        write(self.root / 'plugin-settings' / 'compaction.json', {
            'schema': 2, 'default': {'scheduler': 'proportional', 'budget': 900},
            'harnesses': {'claude': {'builder': {
                              'effort': 'high', 'claude_max_retries': 5,
                              'rate_limit': {'retries': 4, 'wait_seconds': {'first': 5, 'max': 60}}}},
                          'codex': {'enabled': False, 'default': {'scheduler': 'uniform', 'budget': 10},
                                    'builder': {'model': 'gpt-x'}}}})
        loaded = config.load(self.root)
        claude = loaded.for_harness('claude', {'model': 'sonnet', 'effort': 'medium', 'claude_max_retries': 3})
        codex = loaded.for_harness('codex', {'model': 'codex-default', 'effort': 'medium'})
        pi = loaded.for_harness('pi')
        self.assertEqual([claude.enabled, codex.enabled, pi.enabled], [True, False, True])  # codex opted out
        self.assertEqual((claude.builder.model, claude.builder.effort, claude.builder.options),
                         ('sonnet', 'high', {'claude_max_retries': 5}))
        self.assertEqual((claude.builder.rate_limit.retries, claude.builder.rate_limit.first,
                          claude.builder.rate_limit.maximum), (4, 5.0, 60.0))
        self.assertEqual(claude.default.scheduler, 'proportional')
        self.assertEqual((codex.builder.model, codex.builder.effort, codex.builder.options), ('gpt-x', 'medium', {}))
        self.assertEqual(codex.builder.rate_limit, config.RateLimit())
        self.assertEqual(codex.default, config.Schedule('uniform', 10))
        self.assertEqual(config.describe(claude)['builder']['claude_max_retries'], 5)

    def test_mistakes_are_reported_with_their_place(self):
        cases = [({'enabled': 'yes'}, 'enabled'), ({'default': {'scheduler': 'nope'}}, 'Unknown scheduler'),
                 ({'default': {'scheduler': 'uniform', 'k': 2}}, 'does not take'),
                 ({'builder': {'model': 'sonnet'}}, 'belong to one harness'),
                 ({'harnesses': {'claude': {'builder': {'concurrency': 0}}}}, 'concurrency'),
                 ({'harnesses': {'claude': {'builder': {'rate_limit': {'claude_max_retries': 3}}}}}, 'rate_limit'),
                 ({'harnesses': {'claude': {'builder': {'rate_limit': {'wait_seconds': {'first': 10, 'max': 5}}}}}}, 'max'),
                 ({'harnesses': {'claude': {'builder': {'model': ''}}}}, 'harnesses.claude'),
                 ({'harnesses': {'claude': {'builder': {'fallback_model': 5}}}}, 'fallback_model'),
                 ({'colour': 'red'}, 'Unknown')]
        for value, expected in cases:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, expected):
                    config.parse(value)  # what every settings file and every conversion goes through

    def test_an_agent_follows_the_default_until_given_its_own_scheduler(self):
        agent = self.root / 'state/agents/a'
        settings = config.Settings(True, config.Schedule('last_k_raw', 0, 2))
        self.assertEqual(config.schedule_for(agent, settings), (settings.default, 'universe'))
        config.save_schedule(agent, config.Schedule('recency_boosted', 500, recency_ratio=2.0))
        mine, origin = config.schedule_for(agent, settings)
        self.assertEqual((mine.scheduler, mine.budget, mine.recency_ratio, origin), ('recency_boosted', 500, 2.0, 'agent'))
        self.assertEqual(json.loads(config.agent_file(agent).read_text()),
                         {'scheduler': 'recency_boosted', 'budget': 500, 'recency_ratio': 2.0, 'recency_half_life': 10.0})
        config.save_schedule(agent, None)
        self.assertEqual(config.schedule_for(agent, settings)[1], 'universe')

    def test_waits_grow_to_their_cap_and_honor_retry_after(self):
        limits = config.RateLimit(first=20, multiplier=2, maximum=300)
        self.assertEqual([limits.wait(attempt) for attempt in range(1, 7)], [20, 40, 80, 160, 300, 300])
        self.assertEqual(limits.wait(1, retry_after=90), 90)
        self.assertEqual(limits.wait(1, retry_after=9000), 300)


class ArgumentsTest(unittest.TestCase):
    def test_a_compaction_commands_arguments_are_one_off_scheduler_settings(self):
        cases = {'': {}, '  ': {}, 'proportional 60k': {'scheduler': 'proportional', 'budget': 60000},
                 'budget=20k k=4': {'budget': 20000, 'k': 4}, '1.5M': {'budget': 1500000}, 'BUDGET=60_000': {'budget': 60000},
                 'scheduler=recency_boosted recency-ratio=2.5 recency_half_life=8':
                     {'scheduler': 'recency_boosted', 'recency_ratio': 2.5, 'recency_half_life': 8.0},
                 'image_mode=keep_all uniform': {'image_mode': 'keep_all', 'scheduler': 'uniform'}}
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(config.parse_arguments(text), expected)
        self.assertEqual(config.parse_arguments(None), {})

    def test_anything_else_is_refused_with_what_is_accepted(self):
        cases = {'keep the plan': "unknown argument 'keep'", 'colour=red': "unknown setting 'colour'",
                 'budget=': 'budget has no value', 'budget=lots': 'budget must be a whole number',
                 '0.5': 'budget must be a whole number', 'k=two': 'k must be a whole number',
                 'recency_ratio=high': 'recency_ratio must be a number', '60k budget=1': 'budget is given twice',
                 'uniform proportional': 'scheduler is given twice'}
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    config.parse_arguments(text)
                self.assertIn(expected, str(caught.exception))
                self.assertIn('It accepts a scheduler name (last_k_raw, proportional', str(caught.exception))

    def test_changes_apply_on_top_of_a_schedule_and_are_checked_as_a_whole(self):
        base = config.Schedule('last_k_raw', 0, 2)
        self.assertEqual(config.override(base, {'budget': 5000}), config.Schedule('last_k_raw', 5000, 2))
        self.assertEqual(config.override(base, {'scheduler': 'proportional', 'k': None}),
                         config.Schedule('proportional', 0))
        self.assertEqual(config.override(config.Schedule('proportional', 9, image_mode='keep_all'),
                                         {'scheduler': 'last_k_raw'}),
                         config.Schedule('last_k_raw', 9, 2, image_mode='keep_all'))
        with self.assertRaisesRegex(ValueError, 'proportional does not take k'):
            config.override(base, {'scheduler': 'proportional', 'k': 3})


class ScheduleTest(unittest.TestCase):
    def test_last_k_raw_keeps_the_tail_whole_even_at_budget_zero(self):
        turns = [turn(f't{i}') for i in range(5)]
        shares, _ = schedule.allocate(turns, config.Schedule('last_k_raw', 0, 2))
        self.assertEqual([shares[t.id] for t in turns], [0, 0, 0, 400, 400])
        self.assertEqual([schedule.needs_tree(t, shares[t.id]) for t in turns], [True, True, True, False, False])
        shares, _ = schedule.allocate(turns, config.Schedule('last_k_raw', 300, 0))
        self.assertEqual(sum(shares.values()), 300 - 5 * 5)  # the prompts' text comes off the top

    def test_the_budget_covers_prompts_and_the_raw_tail_as_in_v1(self):
        turns = [turn(f't{i}') for i in range(4)]
        shares, _ = schedule.allocate(turns, config.Schedule('last_k_raw', 1000, 2))
        self.assertEqual([shares[t.id] for t in turns], [90, 90, 400, 400])  # (1000 - 4 * 5 - 800) / 2

    def test_prompt_images_are_kept_newest_first_while_they_fit(self):
        turns = [turn(f't{i}') for i in range(4)]
        for t in turns[:3]:
            t.prompt = Leaf('user_text', (f'{t.id}-prompt',), 305, images=300)
        cases = [(config.Schedule('proportional', 1300), {'t1', 't2'}),  # half of 1300 - 20 fits two
                 (config.Schedule('proportional', 1300, image_mode='keep_all'), {'t0', 't1', 't2'}),
                 (config.Schedule('proportional', 1300, image_mode='drop_all'), set()),
                 (config.Schedule('last_k_raw', 0, 2), {'t2'})]  # the raw tail keeps its own
        for value, kept in cases:
            with self.subTest(schedule=value):
                shares, images = schedule.allocate(turns, value)
                self.assertEqual(images, kept)
        shares, _ = schedule.allocate(turns, config.Schedule('proportional', 1300))
        self.assertLessEqual(sum(shares.values()), 1300 - 20 - 600)

    def test_every_scheduler_stays_within_its_budget(self):
        turns = [turn('a', 2), turn('b', 8), turn('c', 4, tokens=500)]
        for name in ('proportional', 'uniform', 'recency_boosted'):
            with self.subTest(name=name):
                shares, _ = schedule.allocate(turns, config.Schedule(name, 1000))
                self.assertLessEqual(sum(shares.values()), 1000)
                self.assertEqual(set(shares), {'a', 'b', 'c'})
        boosted, _ = schedule.allocate([turn('old'), turn('new')], config.Schedule('recency_boosted', 1000))
        self.assertGreater(boosted['new'], boosted['old'])

    def test_expansion_undoes_the_newest_merges_that_fit(self):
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

    def test_status_keeps_recent_errors_and_failures(self):
        store = Store(self.root / 'state/agents/a')
        for index in range(25):
            store.add_error({'message': f'e{index}'})
        self.assertEqual([error['message'] for error in store.status()['errors']][-1], 'e24')
        self.assertEqual(len(store.status()['errors']), 20)
        store.set_failure('t', 'refused')
        store.set_failure('t', 'refused again')
        self.assertEqual(store.status()['failures']['t']['count'], 2)
        self.assertIsNotNone(store.recent_failure('t', 60))
        store.set_failure('t', None)
        self.assertIsNone(store.recent_failure('t', 60))


class BuildTest(AgentTest):
    def setUp(self):
        super().setUp()
        self.store = Store(self.root / 'state/agents/a')
        self.events = Events()
        self.reporter = Reporter(self.store, self.events)

    def test_a_tree_is_built_merge_by_merge_and_cached(self):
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

    def test_rate_limits_wait_and_retry_the_same_step(self):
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

    def test_running_out_of_rate_limit_retries_fails_the_turn_without_turn_retries(self):
        source = FakeSource([turn('t', 3)], [MergeError('rate_limit', 'HTTP 429')] * 10)
        failures = Build(source, self.store, FAST, self.reporter).turns(source.turns())
        self.assertIn('still rate limited after 3 retries', failures['t'])
        self.assertEqual(source.calls, 4)
        self.assertIn('t', self.store.status()['failures'])

    def test_other_failures_retry_at_once_from_the_frontier_reached(self):
        source = FakeSource([turn('t', 4)])
        original = source.merge
        sequence = iter([None, MergeError('refused', 'no'), MergeError('invalid', 'not json'), None, None])

        def merge(t, frontier, builder):
            failure = next(sequence)
            if failure:
                raise failure
            return original(t, frontier, builder)
        source.merge = merge
        t = source.turns()[0]
        self.assertEqual(Build(source, self.store, FAST, self.reporter).turns([t]), {})
        self.assertEqual(t.root.id, 2)
        self.assertEqual([(e['kind'], e['retrying'], e['attempt']) for e in self.events.of('error')],
                         [('refused', True, 1), ('invalid', True, 2)])

    def test_a_turn_fails_after_its_retries_and_an_invalid_span_counts(self):
        source = FakeSource([turn('t', 3)])
        source.merge = lambda t, frontier, builder: Merge(0, 1, 'too small')
        failures = Build(source, self.store, FAST, self.reporter).turns(source.turns())
        self.assertIn('invalid', failures['t'])
        self.assertEqual([e['retrying'] for e in self.events.of('error')], [True, True, True, False])

    def test_a_turn_still_refused_after_its_retries_continues_with_the_fallback_model(self):
        source = FakeSource([turn('t', 4)])
        original, models = source.merge, []
        refusals = iter([None, 'refused', 'refused', None, None])

        def merge(t, frontier, builder):
            models.append(builder.model)
            if next(refusals):
                raise MergeError('refused', 'no')
            return original(t, frontier, builder)
        source.merge = merge
        builder = config.Builder(model='strong', fallback_model='lenient', turn_retries=1, rate_limit=FAST.rate_limit)
        t = source.turns()[0]
        self.assertEqual(Build(source, self.store, builder, self.reporter).turns([t]), {})
        self.assertEqual(models, ['strong', 'strong', 'strong', 'lenient', 'lenient'])
        self.assertIn('continuing this turn with lenient', (self.store.directory / 'build.log').read_text())
        stored = json.loads(self.store.tree_path('t').read_text())
        self.assertEqual([merge['model'] for merge in stored['merges']], ['strong', 'lenient', 'lenient'])
        source = FakeSource([turn('u', 3)], [MergeError('refused', 'no')] * 4)
        failures = Build(source, self.store, config.Builder(fallback_model=None, turn_retries=1, rate_limit=FAST.rate_limit),
                         self.reporter).turns(source.turns())
        self.assertIn('refused', failures['u'])
        self.assertEqual(source.calls, 2)

    def test_usage_limits_are_not_retried(self):
        source = FakeSource([turn('t', 3)], [MergeError('usage_limit', 'limit reached')])
        failures = Build(source, self.store, FAST, self.reporter).turns(source.turns())
        self.assertIn('usage_limit', failures['t'])
        self.assertEqual(source.calls, 1)

    def test_a_turn_another_builder_holds_is_waited_for_or_left(self):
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
        self.assertEqual(Build(source, self.store, FAST, self.reporter).turns([t]), {})
        self.assertEqual(t.root.summary, 'built elsewhere')
        self.assertEqual(source.calls, 0)
        self.assertIn('waiting', [event['phase'] for event in self.events.of('progress')])

    def test_cancel_stops_a_wait(self):
        source = FakeSource([turn('t', 3)], [MergeError('rate_limit', '429')])
        cancel = threading.Event()
        slow = config.Builder(rate_limit=config.RateLimit(retries=3, first=30, maximum=30))
        threading.Timer(0.2, cancel.set).start()
        with self.assertRaises(Cancelled):
            Build(source, self.store, slow, self.reporter, cancel).turns(source.turns())

    def test_turns_build_in_parallel_up_to_the_concurrency(self):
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
        source = FakeSource([turn(f't{i}', 3) for i in range(4)])
        payload, stats = pipeline.compact(self.agent(source), [], Reporter(Store(self.root / 'state/agents/a')))
        self.assertEqual(source.calls, 4)  # two summarized turns of three leaves each
        self.assertEqual([len(source.rendered[f't{i}']) for i in range(4)], [1, 1, 3, 3])
        self.assertIsInstance(source.rendered['t0'][0], Node)
        self.assertEqual(payload['count'], 8)
        self.assertEqual((stats['turns'], stats['summarized']), (4, 2))
        self.assertLess(stats['tokens_after'], stats['tokens_before'])
        source.calls = 0
        pipeline.compact(self.agent(source), [], Reporter(Store(self.root / 'state/agents/a')))
        self.assertEqual(source.calls, 0)

    def test_turns_the_harness_drops_are_neither_built_nor_rendered(self):
        turns = [turn(f't{i}', 3) for i in range(4)]
        turns[1].dropped = 'the display-only command /context'
        source = FakeSource(turns)
        payload, stats = pipeline.compact(self.agent(source), [], Reporter(Store(self.root / 'state/agents/a')))
        self.assertEqual(sorted(source.rendered), ['t0', 't2', 't3'])
        self.assertEqual(source.calls, 2)  # only t0 is summarized; t2 and t3 stay raw
        self.assertEqual((stats['turns'], stats['dropped_turns']), (3, 1))

    def test_omitted_content_counts_before_compaction_and_never_after(self):
        turns = [turn(f't{i}', 3) for i in range(3)]
        for t in turns:
            t.omitted = 1000
        payload, stats = pipeline.compact(self.agent(FakeSource(turns)), [], Reporter(Store(self.root / 'state/agents/a')))
        self.assertEqual(stats['tokens_before'], 3 * (5 + 300 + 1000))
        self.assertLess(stats['tokens_after'], 3 * (5 + 300))

    def test_a_turn_without_a_tree_fails_the_whole_compaction(self):
        source = FakeSource([turn(f't{i}', 3) for i in range(3)], [MergeError('usage_limit', 'limit reached')])
        with self.assertRaisesRegex(pipeline.CompactionError, 'Could not build 1 summary tree'):
            pipeline.compact(self.agent(source), [], Reporter(Store(self.root / 'state/agents/a')))
        self.assertIsNone(source.rendered)

    def test_nothing_to_compact_is_an_error(self):
        with self.assertRaisesRegex(pipeline.CompactionError, 'no conversation'):
            pipeline.compact(self.agent(FakeSource([])), [], Reporter(Store(self.root / 'state/agents/a')))

    def test_plan_reports_each_turns_share(self):
        rows = pipeline.plan([turn('a', 3), turn('b', 3)], config.Schedule('last_k_raw', 0, 1))
        self.assertEqual([(row['turn'], row['raw'], row['needs_tree']) for row in rows], [('a', False, True), ('b', True, False)])


class EntryPointTest(AgentTest):
    def setUp(self):
        super().setUp()
        self.directory = self.root / 'state/agents/a'

    def patched(self, source, enabled=True, background=True):
        settings = config.Settings(enabled, config.Schedule('last_k_raw', 0, 1),
                                   config.Builder(background=background, rate_limit=FAST.rate_limit))
        agent = pipeline.Agent(self.root, self.directory, 'fake', settings, source)
        return patch.object(entry, '_agent', return_value=agent)

    def test_compaction_turned_off_while_an_agent_runs_hands_its_compaction_to_the_harness(self):
        # The harness turned off, or settings that cannot be used, after the agent launched with compaction on:
        # its /compact is the harness's own at once (no restart), and the guard lets it through.
        cases = [('off', self.patched(FakeSource([turn('t0', 3)]), enabled=False),
                  'compaction is off for the fake harness in this universe'),
                 ('unusable', patch.object(entry, '_agent', side_effect=config.Unusable('k must be a whole number')),
                  'k must be a whole number')]
        for name, patched, reason in cases:
            with self.subTest(name):
                events = Events()
                with patched:
                    self.assertEqual(entry.install(str(self.directory), {'trigger': 'manual'}, events), 0)
                    self.assertEqual(events.items, [{'event': 'unavailable', 'message': reason}])
                    with patch.dict(os.environ, {'MV2_AGENT_DIR': str(self.directory)}), \
                            patch('sys.stderr', new=io.StringIO()) as err:
                        self.assertEqual(entry.guard(json.dumps({'trigger': 'manual'})), 0)
                    self.assertIn(reason, err.getvalue())
        # On, but the hook did not install: the guard refuses the harness's own compaction.
        with self.patched(FakeSource([turn('t0', 3)])), patch.dict(os.environ, {'MV2_AGENT_DIR': str(self.directory)}), \
                patch('sys.stderr', new=io.StringIO()):
            self.assertEqual(entry.guard(json.dumps({'trigger': 'manual'})), 2)
        # A subagent's own compaction is always the harness's.
        self.assertEqual(entry.guard(json.dumps({'agent_id': 'a1'})), 0)

    def test_an_unconverted_compaction_json_hands_compaction_to_the_harness(self):
        # A session launched with the guard, in a universe whose compaction.json mv2 has not converted yet:
        # never the defaults in place of its real settings, and never a blocked /compact either.
        (self.root / config.SETTINGS).unlink(missing_ok=True)
        write(self.root / 'compaction.json', {'enabled': True})
        unconverted = patch.object(entry, '_agent', side_effect=config.NotConverted(config.NOT_CONVERTED))
        events = Events()
        with unconverted:
            self.assertEqual(entry.install(str(self.directory), {'trigger': 'manual'}, events), 0)
        self.assertEqual(events.items, [{'event': 'unavailable', 'message': config.NOT_CONVERTED}])
        with patch.dict(os.environ, {'MV2_AGENT_DIR': str(self.directory)}), patch('sys.stderr', new=io.StringIO()) as err:
            self.assertEqual(entry.guard(json.dumps({'trigger': 'manual'})), 0)  # the harness compacts on its own
        self.assertIn('has not been converted', err.getvalue())
        with unconverted, patch('sys.stdout', new=io.StringIO()) as out:
            self.assertEqual(entry.main(['status', '--agent-dir', str(self.directory)]), 0)
        self.assertEqual(json.loads(out.getvalue()), {'event': 'status', 'enabled': False, 'problem': config.NOT_CONVERTED})
        # Once converted, the guard refuses the harness's own compaction again.
        write(self.root / config.SETTINGS, {'schema': 2})
        with patch.dict(os.environ, {'MV2_AGENT_DIR': str(self.directory)}), patch('sys.stderr', new=io.StringIO()):
            self.assertEqual(entry.guard(json.dumps({'trigger': 'manual'})), 2)

    def test_install_streams_progress_then_messages_then_the_result(self):
        events = Events()
        with self.patched(FakeSource([turn('t0', 3), turn('t1', 2)])):
            self.assertEqual(entry.install(str(self.directory), {'trigger': 'manual'}, events), 0)
        kinds = [event['event'] for event in events.items]
        self.assertEqual(kinds[-1], 'result')
        self.assertEqual(kinds.count('message'), events.items[-1]['count'])
        self.assertLess(kinds.index('progress'), kinds.index('message'))
        payload = json.loads(Path(events.items[-1]['path']).read_text())
        self.assertEqual(payload['install_id'], events.items[-1]['install_id'])
        self.assertIsNone(Store(self.directory).status()['activity'])

    def test_install_applies_the_commands_arguments_to_this_compaction_only(self):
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

    def test_install_refuses_arguments_it_does_not_understand_before_any_work(self):
        for text, expected in (('keep the plan', "unknown argument 'keep'"), ('proportional k=3', 'does not take k')):
            with self.subTest(text=text):
                events = Events()
                source = FakeSource([turn('t0', 3), turn('t1', 2)])
                with self.patched(source):
                    self.assertEqual(entry.install(str(self.directory), {'instructions': text}, events), 1)
                self.assertEqual([event['event'] for event in events.items], ['failed'])
                self.assertIn("the compaction command's arguments", events.items[-1]['message'])
                self.assertIn(expected, events.items[-1]['message'])
                self.assertEqual((source.calls, source.rendered), (0, None))
                held = Store(self.directory).install_lock()
                self.assertIsNotNone(held)  # no lock was left behind
                held.release()

    def test_install_fails_with_a_message_instead_of_a_partial_result(self):
        cases = [(FakeSource([turn('t0', 3), turn('t1', 2)], [MergeError('usage_limit', 'limit reached')]), True,
                  'Could not build'),
]
        for source, enabled, expected in cases:
            with self.subTest(expected=expected):
                events = Events()
                with self.patched(source, enabled):
                    self.assertEqual(entry.install(str(self.directory), {}, events), 1)
                self.assertEqual(events.items[-1]['event'], 'failed')
                self.assertIn(expected, events.items[-1]['message'])
                self.assertFalse(events.of('message'))

    def test_install_reports_a_crash_and_refuses_a_second_compaction(self):
        source = FakeSource([turn('t0', 3), turn('t1', 2)])
        source.render = lambda *args: 1 / 0
        events = Events()
        with self.patched(source):
            self.assertEqual(entry.install(str(self.directory), {}, events), 1)
        self.assertIn('unexpected error', events.items[-1]['message'])
        self.assertIn('ZeroDivisionError', (self.directory / 'compaction/build.log').read_text())
        held = Store(self.directory).install_lock()
        events = Events()
        with self.patched(FakeSource([turn('t0', 3)])):
            self.assertEqual(entry.install(str(self.directory), {}, events), 1)
        self.assertIn('already running', events.items[-1]['message'])
        held.release()

    def test_the_status_line_item_is_written_where_the_status_is_learned(self):
        item = self.directory / 'status-items' / 'compaction.txt'
        self.assertEqual(entry.line({'enabled': True, 'trees': 70, 'turns': 76, 'building': True, 'failed': 2}, True),
                         'trees 70/76 · building · 2 failed · /compact failed')
        self.assertEqual(entry.line({'enabled': True, 'trees': 3}), '')  # no count learned: no item
        self.assertEqual(entry.line({'enabled': False, 'trees': 3, 'turns': 4}), '')
        with self.patched(FakeSource([turn('t0', 3), turn('t1', 3)])):
            entry.status(entry._agent(str(self.directory)), Events(), marker='all')
            self.assertEqual(item.read_text(), 'trees 0/2\n')
            # A compaction that fails says so until one succeeds.
            self.assertEqual(entry.install(str(self.directory), {'instructions': 'keep the plan'}, Events()), 1)
            # (no turn end recorded here, so the newest turn does not count yet)
            self.assertEqual(item.read_text(), 'trees 0/1 · /compact failed\n')
            self.assertEqual(entry.install(str(self.directory), {'trigger': 'manual'}, Events()), 0)
            self.assertNotIn('/compact failed', item.read_text())
        with self.patched(FakeSource([turn('t0', 3)]), enabled=False):
            entry.status(entry._agent(str(self.directory)), Events())
        self.assertFalse(item.exists())  # off: no item

    def test_status_counts_completed_turns_and_those_with_their_tree(self):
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
        # Off: no counts ("trees N/M" has one meaning, and there is nothing to count it over).
        self.assertEqual(events.items[-1], {'event': 'status', 'enabled': False, 'building': False, 'failed': 1})

    def test_background_stores_the_turn_end_and_starts_settle_in_its_own_session(self):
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

    def test_an_older_settle_that_finishes_late_never_overwrites_a_newer_turn_ends_status(self):
        # Each turn end starts its own settle; an older one can finish after a newer one (it waited on a slower
        # transcript, say). It must not put back its older count: the newer marker is the one recorded.
        item = self.directory / 'status-items' / 'compaction.txt'

        class ByMarker(FakeSource):
            def completed(self, turns, marker):
                return turns[:{'m1': 1, 'm2': 2}.get(marker, len(turns))]

        source = ByMarker([turn('t0', 1), turn('t1', 1), turn('t2', 1)])
        store = Store(self.directory)
        with self.patched(source, background=False), patch.object(entry, 'worker') as worker:
            store.mark_turn_end('m2')
            entry.settle(str(self.directory), 'm2', sleep=lambda seconds: None)
            self.assertEqual(item.read_text(), 'trees 2/2\n')
            entry.settle(str(self.directory), 'm1', sleep=lambda seconds: None)  # the older turn end's, late
            worker.assert_not_called()
        self.assertEqual(item.read_text(), 'trees 2/2\n')
        self.assertEqual(store.status()['counts']['turns'], 2)
        self.assertEqual(store.turn_end(), 'm2')

    def test_settles_publish_one_at_a_time_so_the_newest_turn_end_is_written_last(self):
        # The older settle is computing its count (holding the publishing lock) when the newer turn end is
        # recorded and its settle starts: the newer one waits, then writes last.
        item = self.directory / 'status-items' / 'compaction.txt'
        entered, release = threading.Event(), threading.Event()

        class Slow(FakeSource):
            def completed(self, turns, marker):
                if marker == 'm1':
                    entered.set()
                    release.wait(5)
                return turns[:{'m1': 1, 'm2': 2}.get(marker, len(turns))]

        store = Store(self.directory)
        quick = {'sleep': lambda seconds: None}
        with self.patched(Slow([turn('t0', 1), turn('t1', 1), turn('t2', 1)]), background=False), \
                patch.object(entry, 'worker'):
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

    def test_an_agent_removed_while_its_builder_runs_is_never_recreated(self):
        # A background builder outlives its caller, and the agent can go to the trash meanwhile: the builder
        # stops, and nothing it writes afterwards recreates the agent's folder (it would read as a damaged agent).
        directory = self.directory

        class Removing(FakeSource):
            def merge(inner, turn, frontier, builder):
                if directory.exists():
                    shutil.rmtree(directory)  # moved to the trash mid-build
                return super().merge(turn, frontier, builder)

        source = Removing([turn('t0', 3), turn('t1', 3), turn('t2', 3)])
        with self.patched(source):
            Store(directory).mark_turn_end('all')
            self.assertEqual(entry.worker(str(directory)), 0)
        self.assertFalse(directory.exists())
        self.assertEqual(source.calls, 1)  # no model call is spent on a turn of an agent that is gone

    def test_an_agent_removed_between_the_check_and_the_write_is_not_recreated_either(self):
        # The store's own "properties.json still there" check can pass just before the folder goes: mv2's
        # ensure_dir, write_json and lock (API 1.10) then refuse instead of making the folder again.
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

    def test_an_agent_removed_while_its_settle_waits_is_never_recreated(self):
        # mv2 remove of a Claude agent with compaction on: its session's last turn end started a settle, which is
        # still waiting for the turn's rows when the folder moves to the trash.
        source = FakeSource([turn('t0', 3), turn('t1', 3)])
        source.still_storing = [True, True, True]
        removed = []

        def sleep(seconds):
            if not removed:
                shutil.rmtree(self.directory)
                removed.append(True)

        with self.patched(source), patch.object(entry.subprocess, 'Popen') as popen:
            Store(self.directory).mark_turn_end('all')
            self.assertEqual(entry.settle(str(self.directory), 'all', sleep=sleep), 0)
            popen.assert_not_called()
        self.assertEqual(removed, [True])
        self.assertFalse(self.directory.exists())
        self.assertEqual(source.calls, 0)

    def test_nothing_writes_into_the_folder_of_an_agent_that_is_gone(self):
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
        source = FakeSource([turn('t0', 3), turn('t1', 3)])
        with self.patched(source):
            Store(self.directory).mark_turn_end('all')
            self.assertEqual(entry.worker(str(self.directory)), 0)
        self.assertEqual(Store(self.directory).tree_count(), 2)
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

    def test_guard_allows_subagents_and_refuses_the_session(self):
        with patch.dict(os.environ, {'MV2_AGENT_DIR': str(self.directory)}), patch('sys.stderr', new=io.StringIO()) as err:
            self.assertEqual(entry.guard(json.dumps({'trigger': 'auto', 'agent_id': 'sub'})), 0)
            self.assertEqual(entry.guard(json.dumps({'trigger': 'manual'})), 2)
            self.assertEqual(entry.guard('not json'), 2)
        self.assertIn('build.log', err.getvalue())

    def test_the_guard_runs_through_mv2s_helper_command(self):
        # New launches' PreCompact guard: `python -m multiverse.plugins run compaction guard`.
        import multiverse
        from multiverse.plugins import config as plugins_config
        plugins_config.set_enabled(self.root, 'compaction', True)
        source = str(Path(multiverse.__file__).resolve().parents[1])
        result = subprocess.run([sys.executable, '-m', 'multiverse.plugins', '-u', str(self.root), 'run', 'compaction', 'guard'],
                                input='{}', text=True, capture_output=True,
                                env={**os.environ, **plugin_path(), 'PYTHONPATH': source})
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn('blocked', result.stderr)


if __name__ == '__main__':
    unittest.main()
