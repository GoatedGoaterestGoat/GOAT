"""The shared source over mv2's normalized transcript (sources/normalized): read against Claude's own source on the
same conversation, rendered, and run."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from compaction_support import compaction
from multiverse.plugins import api
from multiverse.plugins.testing import ClaudeRows
from test_claude_compaction import Fixture

normalized = compaction('sources.normalized')
Leaf, Node = compaction('engine.model').Leaf, compaction('engine.model').Node


def shape(turns):
    return [(turn.id, turn.dropped is None, turn.prompt.refs if turn.prompt else None,
             [(leaf.kind, leaf.refs) for leaf in turn.leaves]) for turn in turns]


class Source(normalized.NormalizedCompaction):
    harness = 'claude'


def conversation():
    """Prompts, thinking, a tool exchange, a steer, prompts answered together, a /multiverse inbox run, a
    display-only /compact, and a newest turn stopped at a call."""
    rows = ClaudeRows()
    rows.prompt('first task')
    rows.response(tool=('c1', 'Bash', {'command': 'ls'}))
    rows.tool_result('c1', 'a.txt')
    rows.steer('also check b')
    rows.response('done, and b')
    rows.turn_end()
    rows.command('/multiverse', 'inbox', 'Message from x: hi')
    rows.command('/compact', '', 'Compacted')
    rows.prompt('second')
    rows.prompt('joined third')
    rows.response('answer to both')
    rows.turn_end()
    rows.prompt('last')
    rows.response(tool=('c2', 'Read', {'file_path': '/x'}))
    return rows.rows


class NormalizedTest(Fixture):
    def normalized_source(self):
        claude = self.source()
        return Source(claude.harness_info, claude.session, claude.agent)

    def test_a_claude_conversation_reads_as_claudes_own_source_reads_it(self):
        """The shared source must give the same turns and leaves as a harness's own reading, or trees built by one
        never fit the other and a steer or joined prompt is summarized where it was kept; command output is the one
        leaf keyed differently (one entry in normalized form, its own row in Claude's)."""
        self.write_transcript(conversation())
        mine, theirs = self.normalized_source().turns(), self.source().turns()

        def comparable(turns):
            return [(turn.id, turn.dropped is None, turn.prompt.refs if turn.prompt and not turn.dropped else None,
                     [(leaf.kind, leaf.refs if not leaf.refs[0].endswith('#output') else None) for leaf in turn.leaves])
                    for turn in turns]
        self.assertEqual([row[:2] + row[2:3] for row in comparable(mine)], [row[:3] for row in comparable(theirs)])
        for (_, _, _, leaves), (_, _, _, own) in zip(comparable(mine), comparable(theirs)):
            self.assertEqual([kind for kind, _ in leaves], [kind for kind, _ in own])
            self.assertEqual([refs for refs in (r for _, r in leaves) if refs], [refs for (_, refs), (_, m) in zip(own, leaves) if m])
        first, inbox, compact, joined, last = mine
        self.assertEqual(first.leaves[1].content['text'], 'also check b')  # the steer, summarizable input
        self.assertEqual([part['text'] for part in joined.prompt.content['parts']], ['second', 'joined third'])
        self.assertEqual((inbox.prompt.content['text'], inbox.leaves[0].content['text']),
                         ('/multiverse inbox', 'Message from x: hi'))
        self.assertEqual(compact.dropped, 'the display-only command /compact')
        self.assertEqual(self.normalized_source().completed(mine, None), [])  # ends are known only after turns()
        source = self.normalized_source()
        source.turns()
        self.assertEqual([turn.id for turn in source.completed(mine, None)], [first.id, inbox.id, compact.id, joined.id])

    def test_the_first_merge_step_sends_the_turns_own_entries_and_no_thinking(self):
        """The builder's first step shows the model the turn itself; thinking in it made models refuse (why GOAT
        leaves it out), and an entry out of context after a compaction must still be sent."""
        rows = ClaudeRows()
        rows.prompt('task')
        rows.add('assistant', message={'id': 'm1', 'role': 'assistant', 'model': 'claude-test',
                                        'content': [{'type': 'thinking', 'thinking': 'secret', 'signature': 'x' * 40}]})
        rows.response(tool=('c1', 'Bash', {'command': 'ls'}))
        rows.tool_result('c1', 'a.txt')
        rows.response('done')
        rows.turn_end()
        rows.compaction()  # the turn is out of context now, and its tree is still built from it
        self.write_transcript(rows.rows)
        source = self.normalized_source()
        turn = source.turns()[0]
        self.assertFalse(turn.leaves[0].content['entries'][0].in_context)
        self.assertGreater(turn.omitted, 0)
        sent = []

        def run(messages, **request):
            sent.append(messages)
            return api.Reply(text='{"start": 0, "end": 2, "summary": "listed and done"}')
        builder = compaction('engine.config').Builder(model='m')
        with patch.object(source, 'run_once', run):
            merged = source.merge(turn, list(turn.leaves), builder)
            self.assertEqual((merged.start, merged.end, merged.summary), (0, 2, 'listed and done'))
            node = Node(1, list(turn.leaves), 'listed and done', 5)
            source.merge(turn, [node], builder)
        first, later = sent
        self.assertIsInstance(first[0], api.normalized.Turn)
        self.assertEqual([entry.kind for entry in first[0].entries], ['prompt', 'tool_call', 'tool_result', 'text'])
        self.assertTrue(all(entry.in_context for entry in first[0].entries))
        self.assertTrue(all(isinstance(message, api.Message) for message in later))  # later steps: built text

    def test_a_compacted_conversation_renders_each_entry_once_with_a_local_id_and_what_it_stands_for(self):
        """The install takes exactly these entries: a summary out of order, a call apart from its result or an ID
        used twice would be refused by mv2 or mislead the model; a call with no result must fail, never be made up."""
        self.write_transcript(conversation())
        turns = [turn for turn in self.normalized_source().turns() if turn.dropped is None]
        first, inbox, joined, last = turns
        node = Node(9, list(first.leaves[1:]), 'checked b too', 3)
        frontiers = {first.id: [first.leaves[0], node], inbox.id: list(inbox.leaves), joined.id: list(joined.leaves)}
        payload = normalized.render([first, inbox, joined], frontiers, ['Summary of turns 1-3'])
        entries = [api.normalized.entry_from_data(data) for data in payload['entries']]
        self.assertEqual([(entry.kind, entry.role) for entry in entries], [
            ('prompt', 'user'), ('prompt', 'user'), ('tool_call', 'assistant'), ('tool_result', 'harness'),
            ('text', 'assistant'), ('prompt', 'user'), ('prompt', 'user'), ('prompt', 'user'), ('prompt', 'user'),
            ('text', 'assistant')])
        self.assertEqual(len({entry.ref for entry in entries}), len(entries))
        N = api.normalized
        for entry in entries:  # public content only, as mv2's replacement takes it: no provenance, no native payload
            self.assertEqual(entry, N.Entry(body=entry.body, ref=entry.ref, role=entry.role))
            if entry.kind == 'prompt':
                self.assertEqual(entry.body, N.Prompt(parts=entry.body.parts))
            if entry.kind in ('tool_call', 'tool_result'):
                self.assertIsNone(entry.body.native)
        self.assertEqual(payload['count'], len(entries))
        self.assertEqual(payload['sources'][4]['stands_for'], [ref for leaf in first.leaves[1:] for ref in leaf.refs])
        self.assertEqual(normalized._texts(entries[0].body.parts), 'Summary of turns 1-3')
        texts = [normalized._texts(entry.body.parts) for entry in entries if entry.kind in ('prompt', 'text')]
        self.assertEqual(texts[3:5], ['/multiverse inbox', 'Message from x: hi'])  # the output once, as its leaf
        with self.assertRaisesRegex(normalized.NormalizedError, 'a tool call with no result'):
            normalized.render([last], {last.id: list(last.leaves)})
        call, result = first.leaves[0].content['entries']
        rows = [  # (how the result is changed, what the render does)
            (dict(content=(N.TextPart(text='out'), N.ImagePart(mime_type='image/png'))), 'noted'),
            (dict(interruption=N.Interruption(kind='rejected'), detail=None), 'interrupted result'),
            (dict(content=(N.OpaquePayload(format='x', data=b'x', harness='codex'),)), 'content'),
        ]
        for change, outcome in rows:
            with self.subTest(outcome=outcome):
                changed = replace(result, body=replace(result.body, **change))
                leaf = Leaf('tool_exchange', first.leaves[0].refs, 5, '', {**first.leaves[0].content,
                                                                           'entries': [call, changed]})
                if outcome == 'noted':
                    native = N.OpaquePayload(format='codex-item', data=b'x', harness='codex')
                    leaf.content['entries'][0] = replace(call, body=replace(call.body, native=native))
                    leaf.content['entries'][1] = replace(changed, body=replace(changed.body, native=native))
                    done = normalized.render([first], {first.id: [leaf]})
                    used, kept = [api.normalized.entry_from_data(data) for data in done['entries'][-2:]]
                    self.assertEqual([part.text for part in kept.body.content], ['out', normalized._note(1)])
                    self.assertEqual((used.body.native, kept.body.native), (None, None))  # never the harness's own
                else:
                    with self.assertRaisesRegex(normalized.NormalizedError, outcome):
                        normalized.render([first], {first.id: [leaf]})

    def test_a_compaction_and_what_it_kept_are_never_read_as_conversation(self):
        """GOAT builds from the originals still on the history: reading a compaction's kept copies (its own install or
        the harness's) would summarize a summary and grow the conversation with every compaction, and the originals
        it covers, out of context now, must still be read."""
        rows = ClaudeRows()
        rows.prompt('before')
        rows.response('answer before')
        rows.turn_end()
        rows.compaction()
        rows.prompt('after')
        rows.response('answer after')
        rows.turn_end()
        self.write_transcript(rows.rows)
        read = self.normalized_source().turns()
        self.assertEqual([(turn.prompt.content['text'], [leaf.content['text'] for leaf in turn.leaves])
                          for turn in read if turn.dropped is None], [('before', ['answer before']), ('after', ['answer after'])])
        N = api.normalized

        def entry(body, role, ref):
            return N.Entry(body=body, role=role, ref=ref)
        kept = (entry(N.Prompt(parts=(N.TextPart(text='a copy'),)), 'user', 'k1'),
                entry(N.Text(parts=(N.TextPart(text='a copied answer'),)), 'assistant', 'k2'))
        turn = N.Turn(id='t', entries=(
            entry(N.Prompt(parts=(N.TextPart(text='ask'),), started_turn=True), 'user', 't'),
            entry(N.SessionContext(kind='setup', text='set-up'), 'harness', 's'),
            entry(N.Thinking(text='thinking it over'), 'assistant', 'th'),
            entry(N.Text(parts=(N.TextPart(text='reply'),)), 'assistant', 'r'),
            entry(N.Compaction(trigger='plugin', kept=kept), 'harness', 'c')))
        found = normalized.read_turn(turn)
        self.assertEqual(([leaf.refs for leaf in found.leaves], found.prompt.refs), ([('r',)], ('t',)))
        self.assertGreater(found.omitted, 0)


class ReadRowsTest(unittest.TestCase):
    def test_images_tool_failures_and_blank_prompts_read_and_render_as_they_are(self):
        """An image counted as tokens it never has drives the budget negative; a failed tool read as a success, or a
        prompt of spaces dropped, misleads the model about what happened; each is easy to miss in a summary."""
        from types import MappingProxyType
        N = api.normalized

        def entry(body, role, ref):
            return N.Entry(body=body, role=role, ref=ref)
        image = N.ImagePart(mime_type='image/png')
        turn = N.Turn(id='t', entries=(
            entry(N.Prompt(parts=(image, image), started_turn=True), 'user', 't'),
            entry(N.ToolCall(call_id='c', arguments=N.ReadFileArgs(path='/x')), 'assistant', 'c'),
            entry(N.ToolResult(call_id='c', detail=N.ReadFileDetail(outcome='error'),
                               content=(N.TextPart(text='no such file'),)), 'harness', 'r'),
            entry(N.Prompt(parts=(N.TextPart(text='and this'), image)), 'user', 's')))
        found = normalized.read_turn(turn)
        self.assertEqual((found.prompt.tokens, found.prompt.images, found.prompt.content['parts'][0]['images']), (0, 0, 2))
        self.assertTrue(found.leaves[0].content['is_error'])  # a failure by the tool's own outcome
        self.assertEqual(found.leaves[1].images, 0)
        rendered = normalized.render([found], {found.id: list(found.leaves)})
        entries = [api.normalized.entry_from_data(data) for data in rendered['entries']]
        self.assertEqual(normalized._texts(entries[0].body.parts), normalized._note(2))
        self.assertEqual(normalized._texts(entries[-1].body.parts), f'and this\n\n{normalized._note(1)}')
        blank = N.Turn(id='b', entries=(entry(N.Prompt(parts=(N.TextPart(text='   '),), started_turn=True), 'user', 'b'),
                                        entry(N.Text(parts=(N.TextPart(text='a reply'),)), 'assistant', 'a')))
        read = normalized.read_turn(blank)
        rendered = normalized.render([read], {read.id: list(read.leaves)})
        self.assertEqual((rendered['dropped'], rendered['count']), (0, 2))  # the reply keeps a prompt before it
        self.assertFalse(normalized._plain(MappingProxyType({'a': N.OpaquePayload(format='x', data=b'x')})))


    def test_a_completed_script_goes_back_as_the_model_saw_it_without_its_inner_record(self):
        """Codex's stock route runs every shell command in a script whose result records the command as a nested
        call, which no replacement carries; refusing it stops nearly every Codex compaction, and dropping more than
        that record would change what the model saw."""
        N = api.normalized
        source, output = 'await tools.exec_command({cmd: "printf hi"})', (N.TextPart(text='hi'),)
        shell = N.ScriptAction(call=N.ToolCall(call_id='i', arguments=N.ShellArgs(command='printf hi')),
                               result=N.ToolResult(call_id='i', detail=N.ShellDetail(state='completed', exit_code=0),
                                                   content=output))
        fetch = N.ScriptAction(call=N.ToolCall(call_id='w', arguments=N.WebFetchArgs(url='https://example.com')))
        image = replace(shell, result=replace(shell.result, content=(N.ImagePart(mime_type='image/png'),)))
        rejected = replace(shell, result=replace(shell.result, detail=None,
                                                 interruption=N.Interruption(kind='rejected', by='user')))
        background = replace(shell, result=replace(shell.result, detail=N.ShellDetail(state='running', task_id='42')))
        failed = replace(shell, result=replace(shell.result, detail=N.ShellDetail(state='error')))

        def render(outcome, actions, interruption=None):
            detail = N.RunScriptDetail(outcome=outcome, wall_time_ms=12, cell_id='cell-1', actions=actions)
            turn = N.Turn(id='t', entries=tuple(N.Entry(body=body, role=role, ref=ref) for body, role, ref in (
                (N.Prompt(parts=(N.TextPart(text='run it'),), started_turn=True), 'user', 't'),
                (N.ToolCall(call_id='c', arguments=N.RunScriptArgs(source=source)), 'assistant', 'c'),
                (N.ToolResult(call_id='c', detail=detail, content=output, interruption=interruption), 'harness', 'r'),
                (N.Text(parts=(N.TextPart(text='done'),)), 'assistant', 'a'))))
            found = normalized.read_turn(turn)
            entries = normalized.render([found], {found.id: list(found.leaves)})['entries']
            return [api.normalized.entry_from_data(data) for data in entries]

        written = render('completed', (shell,))
        call, result = (entry.body for entry in written[1:3])
        self.assertEqual((call.arguments.source, result.content, result.detail),
                         (source, output, N.RunScriptDetail(outcome='completed', wall_time_ms=12, cell_id='cell-1')))
        # Read back as the checkpoint's kept entries: the script shows without its record, and is never read again.
        later = N.Turn(id='n', entries=(
            N.Entry(body=N.Prompt(parts=(N.TextPart(text='next'),), started_turn=True), role='user', ref='n'),
            N.Entry(body=N.Compaction(trigger='plugin', kept=tuple(written)), role='harness', ref='k')))
        kept = [entry.body for entry in later.entries[1].body.kept if isinstance(entry.body, N.ToolResult)]
        self.assertEqual([body.detail.actions for body in kept], [()])
        self.assertEqual(normalized.read_turn(later).leaves, [])
        for name, outcome, actions, interruption in (
                ('an action of a kind not shown to carry nothing more', 'completed', (shell, fetch), None),
                ('an action with content a replacement cannot carry', 'completed', (image,), None),
                ('a command inside with no result', 'completed', (replace(shell, result=None),), None),
                ('a command inside the person declined', 'completed', (rejected,), None),
                ('a command inside interrupted after it finished', 'completed',
                 (replace(shell, result=replace(shell.result, interruption=N.Interruption(kind='user'))),), None),
                ('a command inside left running in the background', 'completed', (background,), None),
                ('a command inside that failed', 'completed', (failed,), None),
                ('a command inside finished but holding a background task', 'completed',
                 (replace(shell, result=replace(shell.result, detail=N.ShellDetail(state='completed', task_id='7'))),),
                 None),
                ('a command inside answered by another call\'s result', 'completed',
                 (replace(shell, result=replace(shell.result, call_id='other')),), None),
                ('a command inside paired only by empty IDs', 'completed',
                 (replace(shell, call=replace(shell.call, call_id=''), result=replace(shell.result, call_id='')),), None),
                ('a command inside marked unanswered', 'completed',
                 (replace(shell, call=replace(shell.call, unanswered=True)),), None),
                ('a script that failed', 'failed', (shell,), None),
                ('an interrupted script', 'completed', (shell,), N.Interruption(kind='user'))):
            with self.subTest(name), self.assertRaisesRegex(normalized.NormalizedError, 'tool call c'):
                render(outcome, actions, interruption)


class ReadGuardTest(unittest.TestCase):
    def test_a_gap_on_any_page_or_a_turn_named_twice_fails_the_read(self):
        """Turns are keyed by ID, so a second turn of one ID silently replaces the first; and a gap on any page, not
        only the last, means part of the conversation is missing. Either way compacting would lose it."""
        import tempfile
        from types import SimpleNamespace
        N = api.normalized

        def turn(ident):
            return N.Turn(id=ident, entries=(N.Entry(body=N.Prompt(parts=(N.TextPart(text=ident),)), role='user',
                                                     ref=ident),), end_state='finished')

        def page(turns, at_end, gap=None):
            return SimpleNamespace(transcript=SimpleNamespace(turns=tuple(turns), gap=gap, tip='t'), turns=tuple(turns),
                                   at_end=at_end, next='n', generation='g')
        rows = [([page([turn('a')], False, gap='lost 3 rows'), page([turn('b')], True)], 'gap'),
                ([page([turn('a')], False), page([turn('b')], True, gap='lost 3 rows')], 'gap'),
                ([page([turn('a')], False), page([turn('a')], True)], 'names turn a twice'),
                ([page([turn('a')], False), page([turn('b')], True)], None),
                ([api.TranscriptUnavailable('in a turn', retry=True, in_turn=True)], 'in a turn')]
        with tempfile.TemporaryDirectory() as folder:
            for pages, fails in rows:
                with self.subTest(fails=fails):
                    served = iter(pages)
                    def read(**where):
                        found = next(served)
                        if isinstance(found, Exception):
                            raise found
                        return found
                    agent = SimpleNamespace(normalized_transcript=read)
                    source = Source(None, SimpleNamespace(directory=folder, harness='x', native_id='s'), agent)
                    if fails:
                        with self.assertRaisesRegex(normalized.NormalizedError, fails):
                            source.turns()
                    else:
                        self.assertEqual([found.id for found in source.turns()], ['a', 'b'])


class HistoryAnswerTest(Fixture):
    """GOAT's answer to mv2's request for an agent's history (engine/history.py), with a normalized source standing
    for the agent's harness and the model's runs faked at the harness."""

    def setUp(self):
        super().setUp()
        if not hasattr(api, 'HistoryRequest'):
            self.skipTest('needs plugin API 1.30')
        support = compaction('support')

        class Answering(normalized.NormalizedCompaction):
            harness = 'claude'
            builder_defaults = {'model': 'm'}
            _check = staticmethod(lambda builder, harness=None, notes=None: None)
        module = type('Descriptor', (), {'Answering': Answering, 'BUILDER_DEFAULTS': {'model': 'm'},
                                         'check_builder': staticmethod(lambda *a: None)})
        self.enterContext(patch.dict(support.SOURCES, {'claude': (module, 'Answering')}))
        compaction('engine.config')  # settings: every turn summarized, so a turn with no tree needs a run
        from compaction_support import configure
        configure(self.root, {'schema': 2, 'default': {'scheduler': 'last_k_raw', 'k': 0, 'budget': 0}})
        rows = ClaudeRows()
        rows.prompt('task')
        rows.response(tool=('c1', 'Bash', {'command': 'ls'}))
        rows.tool_result('c1', 'a.txt')
        rows.response('done')
        rows.turn_end()
        self.write_transcript(rows.rows)
        self.agent = support.MV.universe(self.root).agent(self.agent_dir.name)
        self.runs = []

    def request(self, seconds=5.0, **fields):
        import threading
        import time
        return api.HistoryRequest(id=fields.pop('id', 'r1'), agent=self.agent, mode='idle', reason='manual',
                                  tip=None, generation=None, budget=fields.pop('budget', api.Budget(100000)),
                                  kinds=fields.pop('kinds', frozenset({'prompt', 'text', 'tool_call', 'tool_result'})),
                                  deadline=time.monotonic() + seconds, cancel=threading.Event(), **fields)

    def faked(self, block=False, started=None):
        def run_once(harness, messages, **request):
            self.runs.append(request)
            if started is not None:
                started()
            if block:  # a real call still going: it ends only when its cancel event is set
                request['cancel'].wait(10)
                raise api.RunError('cancelled', kind='cancelled')
            return api.Reply(text='{"start": 0, "end": 2, "summary": "listed and done"}')
        return patch.object(api.Harness, 'run_once', run_once)

    def installs(self):
        """What the answers wrote: installs/ (never, as only mv2 knows what it installed) and offers/."""
        folder = self.agent_dir / 'compaction'
        return sorted(folder.glob('installs/*.json')) + sorted(folder.glob('offers/*.json'))

    def test_a_turn_without_a_tree_is_built_within_the_request_and_installed(self):
        """A compaction must never install a turn it couldn't summarize: the tree of a turn that just ended is built
        in the answer (a run under spend, never later than the deadline), and the install is recorded once."""
        history = compaction('engine.history')
        with self.faked():
            answer = history.answer(self.request())
        self.assertIsInstance(answer, api.Replacement, getattr(answer, 'reason', ''))
        self.assertEqual(len(self.runs), 1)
        self.assertLessEqual(self.runs[0]['timeout'], 5.0)  # no run outlives the request
        self.assertEqual([entry.kind for entry in answer.entries], ['prompt', 'text'])
        self.assertEqual([path.parent.name for path in self.installs()], ['offers'])  # an offer, never an install

    def test_at_the_deadline_a_run_still_going_stops_and_nothing_is_installed_or_tried_again(self):
        """A model run left going past the deadline, or a retry after it, would install late or spend for nothing;
        either the deadline or mv2's cancel must stop it, with a Decline and no install."""
        import time
        history = compaction('engine.history')
        for how in ('deadline', 'cancel'):
            with self.subTest(how=how):
                self.runs.clear()
                # The deadline case leaves the read several times what it takes; mv2's cancel comes during the run.
                request = self.request(seconds=6 if how == 'deadline' else 60)
                started = time.monotonic()
                with self.faked(block=True, started=request.cancel.set if how == 'cancel' else None):
                    answer = history.answer(request)
                self.assertIsInstance(answer, api.Decline)
                self.assertIn('deadline', answer.reason)
                self.assertLess(time.monotonic() - started, 10)
                self.assertEqual(len(self.runs), 1)  # no retry after the stop
                self.assertTrue(self.runs[0]['cancel'].is_set())
                self.assertEqual(self.installs(), [])
        self.assertIsInstance(history.answer(self.request(seconds=-1)), api.Decline)  # expired: nothing runs
        self.assertEqual(len(self.runs), 1)
        self.runs.clear()
        request = self.request(seconds=60)
        with self.faked(started=request.cancel.set):  # the run answers just as mv2 stops waiting
            answer = history.answer(request)
        self.assertIsInstance(answer, api.Decline)
        self.assertEqual((len(self.runs), self.installs()), (1, []))  # a late result is never installed

    def test_the_room_the_harness_leaves_is_the_answers_budget(self):
        """An answer larger than the harness can take would be refused after the builds it paid for; GOAT compacts to
        that room, keeps whole what the settings promise to (last_k_raw's newest turns), and says so when it doesn't
        fit."""
        import json
        from compaction_support import configure
        history = compaction('engine.history')
        configure(self.root, {'schema': 2, 'default': {'scheduler': 'last_k_raw', 'k': 0, 'budget': 5000}})
        with self.faked():
            answer = history.answer(self.request(budget=api.Budget(2000, setup=500, margin=500)))
        self.assertIsInstance(answer, api.Replacement, getattr(answer, 'reason', ''))
        [offer] = self.installs()
        self.assertEqual(json.loads(offer.read_text())['stats']['scheduler']['budget'], 1000)  # capped to the room
        configure(self.root, {'schema': 2, 'default': {'scheduler': 'last_k_raw', 'k': 1, 'budget': 0}})
        self.runs.clear()
        with self.faked():  # the newest turn stays whole, as last_k_raw promises: it doesn't fit, and nothing is run
            answer = history.answer(self.request(id='r4', budget=api.Budget(6)))
        self.assertIsInstance(answer, api.Decline)
        self.assertIn('more than the 6', answer.reason)
        self.assertIn('lower k', answer.reason)  # and what fixes it
        self.assertEqual(len(self.runs), 0)
        configure(self.root, {'schema': 2, 'default': {'scheduler': 'last_k_raw', 'k': 0, 'budget': 0}})
        with self.faked():
            answer = history.answer(self.request(id='r2', budget=api.Budget(3)))
        self.assertIsInstance(answer, api.Decline)
        self.assertIn('more than the 3', answer.reason)
        self.assertIn('leaves no room', history.answer(self.request(id='r3', budget=api.Budget(10, setup=10))).reason)

    def test_below_the_rewrite_level_the_answer_declines_with_the_fix(self):
        """mv2 asks for rewrite before it asks GOAT; this second guard keeps a lower grant from replacing a history
        should that check ever be skipped."""
        support = compaction('support')
        history = compaction('engine.history')
        with self.faked(), patch.object(support.MV, 'access', lambda universe=None: 'act'):
            answer = history.answer(self.request())
        self.assertIsInstance(answer, api.Decline)
        self.assertIn('needs rewrite; run mv2 plugins grant compaction rewrite', answer.reason)
        self.assertEqual((self.runs, self.installs()), ([], []))

    def test_entries_the_harness_cannot_take_are_declined_not_installed(self):
        """mv2 would refuse them anyway; GOAT says which, and records nothing."""
        history = compaction('engine.history')
        with self.faked():
            answer = history.answer(self.request(kinds=frozenset({'prompt'})))
        self.assertIsInstance(answer, api.Decline)
        self.assertIn("can't take text", answer.reason)
        self.assertEqual(self.installs(), [])
