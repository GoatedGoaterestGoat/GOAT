"""GOAT's Codex descriptor under mv2's plugin loader. No native process or provider."""
from dataclasses import replace
import os
import threading
import time
from unittest.mock import patch
from uuid import uuid4

from compaction_support import BaseTest, compaction, configure
from multiverse.harnesses import types
from multiverse.plugins import access, api, harness
from multiverse.runtime import runs
from multiverse.store import write

N = api.normalized
support = compaction('support')
plugin = compaction('plugin')
MODEL = 'gpt-6.1-terra'
KINDS = frozenset({'prompt', 'text', 'tool_call', 'tool_result'})


def prompt(ref, text, started=True):
    return N.Entry(ref=ref, role='user', body=N.Prompt(parts=(N.TextPart(text=text),), started_turn=started))


def reply(ref, text):
    return N.Entry(ref=ref, role='assistant', body=N.Text(parts=(N.TextPart(text=text),)))


def exchange():
    call = N.ToolCall(call_id='run1', arguments=N.ShellArgs(command='pwd'))
    result = N.ToolResult(call_id='run1', detail=N.ShellDetail(state='completed', exit_code=0),
                          content=(N.TextPart(text='/work'),))
    return N.Entry(ref='call', role='assistant', body=call), N.Entry(ref='result', role='harness', body=result)


def sample():
    return N.Turn(id='t1', source_harness='codex', end_state='finished',
                  entries=(prompt('p1', 'Read this exactly.\n'),
                           N.Entry(ref='ctx', body=N.SessionContext(kind='setup', text='INTERNAL')),
                           N.Entry(ref='think', body=N.Thinking(text='REASONING')),
                           *exchange(), reply('final', 'done')))


class CodexTest(BaseTest):
    def setUp(self):
        super().setUp()
        self.home = self.work / 'codex-home'
        self.home.mkdir()
        self.enterContext(patch.dict(os.environ, {'CODEX_HOME': str(self.home)}))
        self.directory = self.root / 'state/agents' / str(uuid4())
        self.directory.mkdir(parents=True)
        self.session = str(uuid4())
        write(self.directory / 'properties.json',
              {'id': self.directory.name, 'name': 'worker', 'harness': 'codex', 'workspace': str(self.work),
               'native_session_id': self.session, 'native_session_home': str(self.home),
               'native_storage_environment': {'CODEX_HOME': str(self.home), 'CODEX_SQLITE_HOME': None}})
        self.real_check = api.Harness.check
        self.enterContext(patch.object(api.Harness, 'check', autospec=True, side_effect=self.check))
        self.enterContext(patch.object(api.Agent, 'normalized_transcript', autospec=True, side_effect=self.page))
        self.options = types.RunOptions(supported=True, normalized_schemas=(N.SCHEMA_VERSION,))
        self.enterContext(patch.object(runs, 'options', return_value=self.options))
        self.enterContext(patch.object(runs, 'run_once', side_effect=self.run_model))
        self.models, self.pages, self.calls = [], [], []
        self.turns, self.gap = [sample()], None
        self.settings()

    def settings(self, keep=0, **builder):
        configure(self.root, {'default': {'scheduler': 'last_k_raw', 'k': keep, 'budget': 0},
                              'harnesses': {'codex': {'enabled': True, 'builder': {'model': MODEL, **builder}}}})

    def check(self, harness, model, effort=None):
        self.models.append((harness.name, model, effort))
        if model in {MODEL, 'alias'} and effort in {None, 'medium'}:
            return api.ModelCheck(ok=True, model=MODEL, verified=True)
        return api.ModelCheck(ok=False, reason='unavailable in this catalog')

    def page(self, agent, **where):
        self.pages.append((agent.name, where))
        index = int(where.get('after', '0'))
        transcript = N.NormalizedTranscript(turns=tuple(self.turns[index:index + 1]), tip='pinned', gap=self.gap)
        return api.NormalizedTranscriptPage(transcript=transcript, next=str(index + 1), previous=str(index),
                                            at_end=index + 1 >= len(self.turns), generation='g1')

    def run_model(self, adapter, request, **options):
        self.calls.append((request, options, access.current(), api._ANSWERING.get(), threading.get_ident()))
        return types.RunReply(text='{"start":0,"end":2,"summary":"checked the directory"}', model=MODEL)

    def ask(self, **changes):
        request = api.HistoryRequest(id='request1', agent=None, mode='idle', reason='threshold',
                                     turn='t1', tip='pinned', generation='g1', budget=api.Budget(100000, 500, 500),
                                     kinds=KINDS, deadline=time.monotonic() + 5)
        self.request = replace(request, **changes)
        name, answer = harness.replace_history(self.root, self.directory.name, 'codex', self.request,
                                               accepted='compaction', harness='codex')
        self.assertEqual(name, 'compaction', answer)
        return answer

    def test_handler_limits_the_actual_builder_worker(self):
        """A real worker must inherit the handler's spend limit and deadline even after crossing a thread pool."""
        self.settings(transport_retries=2, effort='medium')
        answer = self.ask()
        self.assertIsInstance(answer, api.Replacement, answer)
        [call] = self.calls
        run, options, level, answering, worker = call
        self.assertNotEqual(threading.get_ident(), worker)
        self.assertEqual(level[0], 'spend')
        self.assertEqual(answering[0], self.request.deadline)
        self.assertIn(options['cancel'], answering[2])
        self.assertLessEqual(options['timeout'], 5)
        self.assertEqual((run.model, run.effort, run.transport_retries), (MODEL, 'medium', None))
        self.assertEqual(options['environment']['CODEX_HOME'], str(self.home))
        self.assertIn(('codex', MODEL, 'medium'), self.models)
        self.assertIsInstance(run.messages[0], N.Turn)
        self.assertEqual([e.kind for e in run.messages[0].entries], ['prompt', 'tool_call', 'tool_result', 'text'])
        self.assertEqual([e.kind for e in answer.entries], ['prompt', 'text'])
        self.assertEqual(answer.entries[0].body.parts[0].text, 'Read this exactly.\n')
        self.assertEqual(answer.entries[1].body.parts[0].text, 'checked the directory')
        self.assertTrue((self.directory / 'compaction/offers/request1.json').is_file())
        self.assertFalse(list((self.directory / 'compaction/installs').glob('*.json')))

    def test_handler_declines_incomplete_history_before_any_model_run(self):
        """A gap must not turn an incomplete pinned read into the agent's new history."""
        self.gap = 'missing rollout'
        answer = self.ask()
        self.assertIsInstance(answer, api.Decline)
        self.assertIn(self.gap, answer.reason)
        self.assertEqual(self.calls, [])
        self.assertFalse(list((self.directory / 'compaction/offers').glob('*.json')))

    def test_disabled_and_missing_builder(self):
        """Enabling the plugin for Claude must neither spend on Codex nor require an unused Codex builder."""
        for own in ({}, {'enabled': False}, {'builder': {'model': MODEL}}, {'enabled': True}):
            with self.subTest(own=own):
                configure(self.root, {'harnesses': {'codex': own}})
                settings, problem = support.state(self.root, 'codex', 'codex')
                if own.get('enabled'):
                    self.assertIn('choose the model', problem)
                else:
                    self.assertIsNone(problem)
                    self.assertFalse(settings.enabled)
                self.assertIsInstance(self.ask(), api.Decline)
                self.assertEqual((self.calls, self.pages), ([], []))
                self.assertFalse([item for item in self.models if item[0] == 'codex'])

    def test_aliases_and_plain_launch(self):
        """Only the enabled definition may require protected storage, including the plain fallback candidate."""
        from shutil import copytree
        copytree(self.root / 'harnesses/codex', self.root / 'harnesses/my-codex')
        rows = plugin.command.overview(self.root)['harnesses']
        self.assertFalse(next(row['enabled'] for row in rows if row['name'] == 'my-codex'))
        info = harness.LaunchInfo(universe=self.root, agent_id=self.directory.name, agent_name='worker',
                                  mode='spawn', family='codex', harness='codex', version=None, bridge=True)

        class Protected(harness.LaunchChecks):
            def history(self, name):
                seen.append(name)

        for active in (None, 'my-codex', 'codex'):
            for name in ('my-codex', 'codex'):
                for bridge in (False, True):
                    with self.subTest(active=active, name=name, bridge=bridge):
                        definitions = {'claude': {'enabled': True}}
                        if active:
                            definitions[active] = {'enabled': True, 'builder': {'model': MODEL}}
                            if active == 'my-codex':
                                definitions[active]['trigger_percent'] = 75
                        configure(self.root, {'harnesses': definitions})
                        seen = []
                        candidate = replace(info, harness=name, bridge=bridge)
                        plan = harness.launch_plan(candidate, checks=Protected())
                        self.assertEqual(seen, ['compaction'] if active == name else [])
                        self.assertEqual('compaction' in plan.plugins, active == name)
                        percent = 75 if name == 'my-codex' else 65
                        expected = {'trigger_percent': percent} if active == name else None
                        self.assertEqual(plan.history_policy, expected)
                        self.assertEqual(plan.record().get('history_policy'), expected)
                        if active == name:
                            self.assertEqual(plan.record()['history'], 'compaction')
                            self.assertIn('history', plan.plugins['compaction']['added'])
                            with self.assertRaises(harness.BrokenPlugins) as refused:
                                harness.launch_plan(candidate, checks=harness.LaunchChecks())
                            self.assertIn('compaction', refused.exception.broken)

    def test_trigger_percent(self):
        """A bad threshold could let the native trigger fire before the next idle checkpoint."""
        for value, valid in [(1, True), (52, True), (75, True), (True, False), (False, False),
                             (0, False), (76, False), (65.0, False), ('65', False), (None, False)]:
            with self.subTest(value=value):
                own = {'enabled': True, 'builder': {'model': MODEL}, 'trigger_percent': value}
                configure(self.root, {'harnesses': {'codex': own}})
                if valid:
                    policy = plugin.history_preflight('codex', self.root, family='codex')
                    self.assertEqual(policy, api.HistoryPolicy(trigger_percent=value))
                else:
                    with self.assertRaisesRegex(api.Error, 'trigger_percent.*1 to 75'):
                        plugin.history_preflight('codex', self.root, family='codex')

    def test_a_harness_setting_is_shown_and_edited_apart_from_its_builder(self):
        """A setting that saves and launches but shows nowhere can't be checked or changed; shown among the builder's
        it reads as a build setting, and Claude, which has none, must look as before."""
        screens = compaction('screens')
        configure(self.root, {'harnesses': {'codex': {'enabled': True, 'builder': {'model': MODEL},
                                                      'trigger_percent': 72}}})
        shown = plugin.command.run(self.root, agent=self.directory.name)
        self.assertEqual((shown['settings'], shown['settings_apply']), ({'trigger_percent': 72}, 'next launch'))
        overview = plugin.command.overview(self.root)
        rows = {row['name']: row for row in overview['harnesses']}
        self.assertEqual(rows['codex']['settings'], {'trigger_percent': {'value': 72, 'default': 65}})
        self.assertEqual(rows['claude']['settings'], {})
        sections = dict(screens.sections(overview))
        own = [item for item in sections['Harness codex'] if item.key == 'codex.trigger_percent']
        self.assertEqual([(item.label, item.group, item.initial, item.help) for item in own],
                         [('trigger percent', None, '72', "Applies at the agent's next launch.")])
        # Labels fit the screen's 22-column label column; Codex, off until turned on, never reads as following GOAT.
        labels = [item.label for items in dict(screens.sections(overview)).values() for item in items]
        self.assertEqual([label for label in labels if len(label) > 22], [])
        unset = {name: dict(item.options)[None] for name, items in sections.items() for item in items
                 if item.key.endswith('.enabled')}
        self.assertEqual((unset['Harness codex'], unset['Harness claude']),
                         ('off unless turned on here', 'follow universe settings'))
        self.assertFalse([item for item in sections['Harness claude'] if 'trigger' in item.key])
        fields = [item for items in sections.values() for item in items]
        values = {item.key: item.initial for item in fields}
        for value, refused in (('70', False), ('76', True)):
            with self.subTest(value=value):
                edited = screens.apply_changes(overview['file'], fields, {**values, 'codex.trigger_percent': value})
                self.assertEqual(edited['harnesses']['codex']['trigger_percent'], int(value))
                if refused:
                    with self.assertRaisesRegex(ValueError, 'trigger_percent.*1 to 75'):
                        plugin.check_settings(support.MV, edited, self.root)
                else:
                    plugin.check_settings(support.MV, edited, self.root)

    def test_grant_for_an_opted_in_harness(self):
        """An act grant could let an opted-in agent start without protection or block an unrelated harness."""
        from multiverse.plugins import config

        class Protected(harness.LaunchChecks):
            def history(self, name):
                pass

        info = harness.LaunchInfo(self.root, self.directory.name, 'worker', 'resume', 'codex', 'codex', None, True)
        self.assertEqual(harness.launch_plan(info, checks=Protected()).history, 'compaction')
        config.set_grant(self.root, 'compaction', 'act')
        other = harness.launch_plan(replace(info, harness='ordinary'), checks=harness.LaunchChecks())
        self.assertIsNone(other.history)
        self.assertNotIn('compaction', other.record()['plugins'])
        with self.assertRaises(harness.BrokenPlugins) as refused:
            harness.launch_plan(info, checks=Protected())
        self.assertIn('mv2 plugins grant compaction rewrite', refused.exception.broken['compaction'])
        self.assertEqual((self.pages, self.calls), ([], []))
        config.set_grant(self.root, 'compaction', 'rewrite')
        self.assertEqual(harness.launch_plan(info, checks=Protected()).history, 'compaction')

    def test_migration_cannot_grant_checkpoint_writes(self):
        """A pre-plugin global switch must never authorize an append to a Codex session or its alias."""
        with patch.object(plugin, '_universe_harnesses', return_value={'codex': 'codex', 'alias': 'codex'}):
            converted, on = plugin.migrate({'enabled': True, 'harnesses': {'alias': {'enabled': True}}}, 'legacy')
        self.assertTrue(on)
        self.assertTrue(converted['harnesses']['claude']['enabled'])
        for name in ('codex', 'alias'):
            self.assertFalse(converted['harnesses'].get(name, {}).get('enabled', False))

    def test_builder_checks_the_allowed_effort_and_only_notes_unusable_backups(self):
        """Accepting the wrong effort at launch could leave a held agent unable to build its tree."""
        for field, value in (('model', 'disallowed'), ('effort', 'unknown')):
            self.settings(**{field: value})
            settings, problem = support.state(self.root, 'codex', 'codex')
            self.assertTrue(settings.enabled)
            self.assertIn('unavailable in this catalog', problem)
        for backup in ('alias', 'unknown'):
            self.settings(fallback_model=backup, transport_retries=4)
            notes = []
            settings, problem = support.state(self.root, 'codex', 'codex', notes=notes)
            self.assertIsNone(problem)
            self.assertTrue(settings.enabled)
            self.assertTrue(any('fallback_model' in note for note in notes))
            self.assertTrue(any('transport_retries' in note for note in notes))

    def test_save_before_enabling_and_check_before_launch(self):
        """Editing settings while GOAT is off has no model access, but a launch must verify the model."""
        from multiverse import plugins
        configure(self.root, {'enabled': False})
        with patch.object(api.Harness, 'check', self.real_check):
            chosen = {'enabled': True, 'builder': {'model': MODEL}}
            plugin.command.save_settings(self.root, {'harnesses': {'codex': chosen}})
            plugins.edit_settings(self.root, 'compaction', {'harnesses.codex.builder.model': 'alias'})
        self.assertEqual(plugin.config.load(self.root).for_harness('codex').builder.model, 'alias')
        self.settings()
        with patch.object(api.Harness, 'check', side_effect=api.ModelsUnavailable('no catalog')):
            with self.assertRaisesRegex(api.Error, 'no catalog'):
                plugin.history_preflight('codex', self.root, family='codex')
        with self.assertRaisesRegex(ValueError, 'choose'):
            support.codex.check_builder(plugin.config.Builder(model='   '))

    def test_bad_backup_is_a_reason_even_when_the_primary_disappears(self):
        """Fallback is called after a refused run. A lost catalog must not crash the worker."""
        _, source = support._agent_source(self.root, self.directory.name)
        builder = plugin.config.Builder(model=MODEL, fallback_model='alias')
        self.assertIn('primary model', source.fallback_problem(builder))
        self.assertIn('unavailable in this catalog', source.fallback_problem(replace(builder, fallback_model='bad')))
        with patch.object(api.Harness, 'check', side_effect=api.ModelsUnavailable('no catalog')):
            self.assertIn('no catalog', source.fallback_problem(builder))

    def test_codex_trees_never_need_the_legacy_conversion(self):
        """A Codex tree predates no grouping change and must not keep the upgrade pending forever."""
        trees = self.directory / 'compaction/trees'
        trees.mkdir(parents=True, exist_ok=True)
        marker = trees / 'unchanged.json'
        marker.write_text('{}')
        with patch.object(support, '_agent_source', side_effect=AssertionError('unexpected conversion')):
            support.updated(self.root, time.monotonic() + 60)
            self.assertTrue(support.settled(self.root))
        self.assertFalse((trees.parent / 'regroup.json').exists())
        self.assertEqual(marker.read_text(), '{}')

    def test_pinned_pages_and_repeated_compactions(self):
        """Each checkpoint's kept list and setup must stay out of later answers even across page boundaries."""
        for count in (1, 2, 3):
            with self.subTest(count=count):
                turns = [sample()]
                for i in range(count):
                    copy = prompt(f'copy-{i}', 'OLD COPY')
                    boundary = N.Entry(ref=f'c-{i}', body=N.Compaction(trigger='plugin' if i else None, kept=(copy,)))
                    old = turns[-1]
                    turns[-1] = replace(old, in_context=False, entries=(*old.entries, boundary))
                    turns.append(N.Turn(id=f'next-{i}', end_state='finished', entries=(
                        N.Entry(ref=f'context-{i}', body=N.SessionContext(kind='setup', text='OLD SETUP')),
                        prompt(f'p-{i}', f'question {i}'), reply(f'r-{i}', f'answer {i}'))))
                self.turns = turns
                self.pages.clear()
                self.settings(keep=10)
                answer = self.ask(id=f'check-{count}')
                self.assertIsInstance(answer, api.Replacement, answer)
                entries = answer.entries
                self.assertNotIn('OLD', repr(entries))
                self.assertEqual(len({e.ref for e in entries}), len(entries))
                self.assertEqual([e.body.parts[0].text for e in entries if e.kind == 'prompt'],
                                 ['Read this exactly.\n', *(f'question {i}' for i in range(count))])
                self.assertEqual([e.kind for e in entries[:4]], ['prompt', 'tool_call', 'tool_result', 'text'])
                self.assertTrue(all(e.body.started_turn is None for e in entries if e.kind == 'prompt'))
                self.assertGreaterEqual(len(self.pages), count + 1)
                for name, where in self.pages:
                    self.assertEqual((name, where['tip'], where['generation']), ('worker', 'pinned', 'g1'))

    def test_newest_unanswered_steer_and_joined_prompts_stay_whole(self):
        """An unanswered steer can be silently lost if only an opening prompt is carried through."""
        self.settings(keep=3)
        self.turns = [N.Turn(id='t2', end_state='interrupted', entries=(
            prompt('p', 'first'), prompt('q', 'joined\n  exactly'), reply('a', 'work'),
            prompt('s', 'wait for me', started=False)))]
        answer = self.ask()
        self.assertIsInstance(answer, api.Replacement, answer)
        self.assertEqual([e.body.parts[0].text for e in answer.entries],
                         ['first', 'joined\n  exactly', 'work', 'wait for me'])
        self.assertEqual([e.role for e in answer.entries], ['user', 'user', 'assistant', 'user'])

    def test_unanswered_call_cannot_be_installed(self):
        """A lone call can make Codex invent a tool result after restart."""
        self.settings(keep=3)
        call, _ = exchange()
        self.turns = [N.Turn(id='interrupted', end_state='interrupted',
                             entries=(prompt('p', 'do the task'), call))]
        answer = self.ask()
        self.assertIsInstance(answer, api.Decline, answer)
        self.assertIn('no result', answer.reason)
        self.assertFalse(list((self.directory / 'compaction/offers').glob('*.json')))

    def test_expiry_cancels_the_worker_and_a_late_run_cannot_install(self):
        """A model that finishes after expiry must not allow the worker to save an offer or begin a retry."""
        started = threading.Event()
        cancelled = threading.Event()
        calls = []

        def blocked(adapter, request, **options):
            calls.append(options)
            started.set()
            if options['cancel'].wait(5):
                cancelled.set()
            return types.RunReply(text='{"start":0,"end":2,"summary":"late"}', model=MODEL)

        with patch.object(runs, 'run_once', blocked):
            answer = self.ask(deadline=time.monotonic() + 1)
            self.assertIsInstance(answer, api.Decline)
            self.assertTrue(started.is_set())
            self.assertTrue(cancelled.wait(2))
            # Core can return before the handler exits. Wait for GOAT to release the install lock.
            store = compaction('engine.store').Store(self.directory)
            deadline = time.monotonic() + 2
            while store.install_holder() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertIsNone(store.install_holder())
        self.assertEqual(len(calls), 1)
        self.assertLessEqual(calls[0]['timeout'], 1)
        self.assertFalse(list((self.directory / 'compaction/offers').glob('*.json')))
        self.assertFalse(list((self.directory / 'compaction/installs').glob('*.json')))

    def test_history_capability_needs_both_launch_records(self):
        """A late adapter refusal can remove the accepted offer and must not leave GOAT advertised as live."""
        info = api.SessionInfo(self.root, self.directory.name, 'codex', 'codex', state='running')
        for accepted, added in ((None, []), ('other', ['history']), ('compaction', []), ('compaction', ['history'])):
            with self.subTest(accepted=accepted, added=added):
                record = {'history': accepted, 'plugins': {'compaction': {'added': added}}}
                result = plugin.capability(support.MV, replace(info, plugins=record))
                self.assertEqual(result.state == 'supported', accepted == 'compaction' and 'history' in added)

    def test_missing_builder_stops_both_launch_candidates_with_the_fix(self):
        """Falling back to a plain launch with no model would silently allow native compaction."""
        configure(self.root, {'harnesses': {'codex': {'enabled': True}}})
        for bridge in (True, False):
            with self.subTest(bridge=bridge):
                info = harness.LaunchInfo(universe=self.root, agent_id=self.directory.name, agent_name='worker',
                                          mode='spawn', family='codex', harness='codex', version=None, bridge=bridge)
                with self.assertRaises(harness.BrokenPlugins) as refused:
                    harness.launch_plan(info, checks=harness.LaunchChecks())
                self.assertIn('choose the model', refused.exception.broken['compaction'])

    def test_a_model_removed_after_launch_stops_only_its_selected_harness(self):
        """A previously legal builder can disappear while other harnesses must remain configurable."""
        from shutil import copytree
        copytree(self.root / 'harnesses/codex', self.root / 'harnesses/ordinary')
        self.settings(model='removed')
        info = harness.LaunchInfo(universe=self.root, agent_id=self.directory.name, agent_name='worker', mode='resume',
                                  family='codex', harness='codex', version=None, bridge=True)
        other = harness.launch_plan(replace(info, harness='ordinary'), checks=harness.LaunchChecks())
        self.assertNotIn('compaction', other.plugins)
        with self.assertRaises(harness.BrokenPlugins) as refused:
            harness.launch_plan(info, checks=harness.LaunchChecks())
        self.assertIn('unavailable in this catalog', refused.exception.broken['compaction'])
        answer = self.ask()
        self.assertIsInstance(answer, api.Decline)
        self.assertIn('unavailable in this catalog', answer.reason)
        self.assertEqual((self.pages, self.calls), ([], []))
