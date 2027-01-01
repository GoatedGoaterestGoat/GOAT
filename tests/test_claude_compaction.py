"""Claude's compaction protocol: transcript reading across compactions, merges through a fake `claude`,
rendering for the mod's hook, launch settings and an install end to end. No model is called."""
import dataclasses
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

from compaction_support import PLUGIN, BaseTest, compaction, configure, plugin_path, unswitched
from multiverse import harnesses
from multiverse.harnesses.types import LaunchContext, LaunchRefused, SessionHandle
from multiverse.store import read, write


entry, config, pipeline = (compaction(f'engine.{name}') for name in ('actions', 'config', 'pipeline'))


def threading_name():
    import threading
    return threading.current_thread().name
Leaf, Node = compaction('engine.model').Leaf, compaction('engine.model').Node
MergeError = compaction('engine.protocol').MergeError
Store = compaction('engine.store').Store
ClaudeCompaction, TranscriptError = compaction('sources.claude').ClaudeCompaction, compaction('sources.claude').TranscriptError
merge, render, transcript = (compaction(f'sources.claude.{name}') for name in ('merge', 'render', 'transcript'))

START = datetime(2026, 9, 1, tzinfo=timezone.utc)

FAKE_CLAUDE = r'''#!{python}
import json, os, re, sys

argv = sys.argv[1:]
if argv == ['--version']:  # mv2 refuses a launch when it can't tell which Claude this is
    print('2.1.335 (Claude Code)')
    sys.exit()
session = argv[argv.index('--resume') + 1]
slug = re.sub(r'[^a-zA-Z0-9]', '-', os.getcwd())
store = os.environ.get('CLAUDE_CONFIG_DIR') or os.path.join(os.environ['HOME'], '.claude')  # as Claude finds it
path = os.path.join(store, 'projects', slug, session + '.jsonl')
rows = [json.loads(line) for line in open(path)]
thinking = any(isinstance(block, dict) and block.get('type') == 'thinking'
               for row in rows for block in (row.get('message', {{}}).get('content') or []) if isinstance(row.get('message', {{}}).get('content'), list))
instruction = argv[argv.index('--') + 1] if '--' in argv else argv[argv.index('-p') + 1]  # mv2 puts the prompt last, after --
with open(os.environ['FAKE_LOG'], 'a') as log:
    messages = [row['message'] for row in rows if 'message' in row]
    log.write(json.dumps({{'argv': argv, 'rows': len(rows), 'thinking': thinking, 'instruction': instruction,
                          'first': messages[0].get('content'), 'kinds': [row.get('type') for row in rows],
                          'assistant': [m['content'][0].get('text', m['content'][0].get('type'))
                                        for m in messages if m.get('role') == 'assistant'],
                          'mv2': sorted(k for k in os.environ if k.startswith('MV2_')),
                          'retries': os.environ.get('CLAUDE_CODE_MAX_RETRIES'),
                          'endpoint': os.environ.get('ANTHROPIC_BASE_URL'), 'effort': os.environ.get('CLAUDE_EFFORT')}}) + '\n')
mode = os.environ.get('FAKE_MODE', 'merge')
if mode == 'slow':  # a merge that takes long enough to be interrupted
    import time
    time.sleep(30)
    mode = 'merge'
if mode == 'refuse':
    print(json.dumps({{'type': 'result', 'is_error': True, 'stop_reason': 'refusal', 'api_error_status': None,
                      'result': "API Error: the model's safeguards flagged this message"}}))
    sys.exit(1)
if mode == 'merge' and '<summary></summary>' in instruction:  # a span summary's run (levels.py)
    print(json.dumps({{'type': 'result', 'is_error': False, 'stop_reason': 'end_turn', 'api_error_status': None,
                      'result': '<summary>The user asked for tasks; the agent did them.</summary>'}}))
elif mode == 'merge':
    print(json.dumps({{'type': 'result', 'is_error': False, 'stop_reason': 'end_turn', 'api_error_status': None,
                      'result': json.dumps({{'start': 0, 'end': 2, 'summary': 'I handled two steps.'}})}}))
elif mode == 'ratelimit':
    print(json.dumps({{'type': 'result', 'is_error': True, 'api_error_status': 429, 'result': 'API Error: 429 rate_limit_error'}}))
    sys.exit(1)
'''


def claude_builder(**changes):
    """Claude's builder settings as an empty compaction.json gives them, with `changes`."""
    from dataclasses import replace
    return replace(config.Config().for_harness('claude', ClaudeCompaction.builder_defaults).builder, **changes)


def compaction_capability(session, runtime=None):
    """The `compaction` capability as `mv2 capabilities` reports it (with the launch's runtime record, if given)."""
    from multiverse.harnesses.types import Capability
    from multiverse.plugins import harness as plugin_harness
    found = plugin_harness.capabilities(plugin_harness.session_info(session, 'claude', runtime), set())
    return Capability(*found['compaction']) if 'compaction' in found else None


class Rows:
    """A Claude transcript under construction: rows chained by parentUuid with rising timestamps."""

    def __init__(self):
        self.rows, self.parent, self.clock = [], None, START

    def add(self, kind, prompt=None, chained=True, **fields):
        self.clock += timedelta(seconds=10)
        row = {'type': kind, 'uuid': fields.pop('uuid', None) or str(uuid4()), 'timestamp': self.clock.isoformat(),
               'parentUuid': self.parent if chained else None, 'sessionId': 's', **fields}
        if prompt:
            row['promptId'] = prompt
        self.rows.append(row)
        self.parent = row['uuid']
        return row

    def user(self, text, prompt, **fields):
        """A user row; a plain prompt carries the origin Claude stores with each message it sends the model (what
        tells mv2 a prompt from what a compaction stored), a command, caveat or meta row none."""
        if isinstance(text, str) and not text.startswith(('<', '/')) and not fields.get('isMeta') \
                and not fields.get('isCompactSummary') and prompt:
            fields.setdefault('origin', {'kind': 'human'})
        return self.add('user', prompt, message={'role': 'user', 'content': text}, **fields)

    def assistant(self, message_id, block, output=0, **fields):
        return self.add('assistant', message={'id': message_id, 'role': 'assistant', 'model': 'claude-test',
                                              'content': [block], 'usage': {'output_tokens': output}}, **fields)

    def result(self, tool_id, text, prompt):
        return self.add('user', prompt, message={'role': 'user', 'content': [
            {'type': 'tool_result', 'tool_use_id': tool_id, 'content': text}]})

    def command(self, name, prompt):
        self.user('<local-command-caveat>Caveat</local-command-caveat>', prompt, isMeta=True)
        self.user(f'<command-name>{name}</command-name>', prompt)
        self.user('<local-command-stdout>Compacted</local-command-stdout>', prompt)

    def boundary(self):
        logical = self.parent
        return self.add('system', subtype='compact_boundary', chained=False, logicalParentUuid=logical,
                        compactMetadata={'trigger': 'manual'})

    def summarize_from(self, row, prompt):
        """Claude's "Summarize from here" at `row`, as 2.1.346 stores it: a boundary that keeps the live rows before
        it and counts the ones from it on, then Claude's summary."""
        marks = [i for i, entry in enumerate(self.rows) if entry.get('subtype') == 'compact_boundary']
        live = self.rows[marks[-1] if marks else 0:]
        at = live.index(row)
        kept, boundary = [entry['uuid'] for entry in live[:at]], self.boundary()
        boundary['logicalParentUuid'] = kept[-1]
        boundary['compactMetadata'].update(messagesSummarized=len(live) - at, preservedMessages={
            'anchorUuid': boundary['uuid'], 'uuids': kept, 'allUuids': kept})
        self.user("Claude's summary", prompt, isCompactSummary=True)


def conversation():
    """Five real turns, two /compact command turns, Claude's own compaction and one of ours."""
    r = Rows()
    ids = {}
    ids['p1'] = r.user('First task', 'p1')
    ids['think1'] = r.assistant('m1', {'type': 'thinking', 'thinking': '', 'signature': 'a' * 400}, 300)
    r.assistant('m1', {'type': 'text', 'text': 'I will look'}, 300)
    ids['use'] = r.assistant('m2', {'type': 'tool_use', 'id': 'tu1', 'name': 'Bash', 'input': {'command': 'ls'}}, 20)
    ids['result'] = r.result('tu1', 'a.txt b.txt', 'p1')
    ids['think2'] = r.assistant('m3', {'type': 'thinking', 'thinking': '', 'signature': 'b' * 100}, 500)
    ids['think3'] = r.assistant('m3', {'type': 'thinking', 'thinking': '', 'signature': 'c' * 300}, 500)
    r.assistant('m3', {'type': 'text', 'text': 'done'}, 500)
    r.add('attachment', attachment={'type': 'environment', 'snapshot': {}})
    r.user('Second', 'p2')
    r.assistant('m4', {'type': 'text', 'text': 'ok'}, 5)
    r.command('/compact', 'p3')
    r.user('Third', 'p4')
    r.assistant('m5', {'type': 'text', 'text': 'three'}, 5)
    r.boundary()
    r.add('user', 'px', message={'role': 'user', 'content': 'This session is being continued...'}, isCompactSummary=True)
    ids['p5'] = r.user('Fourth', 'p5')
    ids['answer5'] = r.assistant('m6', {'type': 'text', 'text': 'four'}, 5)
    r.clock += timedelta(seconds=5)
    ids['ours'] = r.boundary()
    ids['built'] = r.user('First task', 'p6', origin=None)  # a row our install wrote: Claude gives it no origin
    r.add('attachment', attachment={'type': 'deferred_tools_delta', 'addedNames': ['X']})
    ids['copy'] = r.assistant('m6', {'type': 'text', 'text': 'four'}, 0)
    r.command('/compact', 'p6')
    ids['p7'] = r.user('Fifth', 'p7')
    ids['answer7'] = r.assistant('m7', {'type': 'text', 'text': 'five'}, 5)
    return r, ids


class Fixture(BaseTest):
    def setUp(self):
        super().setUp()
        # These start from no settings file (the template ships one) and configure as a converted universe does.
        (self.root / 'plugin-settings' / 'compaction.json').unlink(missing_ok=True)
        self.config = self.work / 'claude-config'
        self.enterContext(patch.dict(os.environ, {'CLAUDE_CONFIG_DIR': str(self.config), 'FAKE_LOG': str(self.work / 'fake.log')}))
        self.session_id = str(uuid4())
        self.agent_dir = self.root / 'state/agents' / str(uuid4())
        self.agent_dir.mkdir(parents=True)
        # As launches record it: the session, the Claude home its launches use and their storage variables.
        write(self.agent_dir / 'properties.json', {'id': self.agent_dir.name, 'name': 'worker', 'harness': 'claude',
                                                   'workspace': str(self.work), 'native_session_id': self.session_id,
                                                   'native_session_home': str(self.config),
                                                   'native_storage_environment': {'CLAUDE_CONFIG_DIR': str(self.config)}})
        fake = self.work / 'fake-claude'
        fake.write_text(FAKE_CLAUDE.format(python=sys.executable))
        fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
        harness = self.root / 'harnesses/claude/harness.json'
        value = json.loads(harness.read_text())
        value['settings'] = {'inbox_bridge': True, 'executable': str(fake)}
        write(harness, value)
        self.adapter = harnesses.load(self.root, 'claude')

    def write_transcript(self, rows):
        path = self.config / 'projects' / '-work' / f'{self.session_id}.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        return path

    def source(self):
        """The Claude source as the plugin builds it: the harness and the session as the API describes them."""
        from multiverse.plugins import api
        mv = compaction('support').MV  # as support.open_agent asks: for this agent (its own home and storage)
        agent = mv.universe(self.root).agent(self.agent_dir.name)
        harness = mv.harness_info(self.root, 'claude', agent=agent)
        session = api.SessionInfo(self.root, self.agent_dir.name, 'claude', 'claude', self.session_id,
                                  workspace=str(self.work))
        return ClaudeCompaction(harness, session, agent)

    def read(self, rows):
        """The turns of a transcript of `rows`, read as the plugin reads it: through mv2."""
        self.write_transcript(rows)
        return self.source().turns()

    def save_payload(self, created, count, sources):
        store = Store(self.agent_dir)
        install_id, path = store.save_install({'messages': [], 'count': count, 'sources': sources})
        value = json.loads(path.read_text())
        value['created_at'] = created
        path.write_text(json.dumps(value))
        return install_id

    def calls(self):
        path = self.work / 'fake.log'
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


class TranscriptTest(Fixture):
    def test_a_rewind_cuts_before_a_mid_turn_attachment_but_never_before_a_prompt_answered_with_the_running_one(self):
        """mv2 labels a prompt Claude answers together with the running one mid_turn (2.1.358 queued prompts, batches
        of task notifications), like a queued steer. Only the steer, an attachment, may be what a rewind went to
        without a user row showing it; taking the joined prompt for one would leave it out though it is live."""
        from types import SimpleNamespace as Row
        tip = compaction('sources.claude.transcript').live_tip

        def row(ref, kind, label, meta=False):
            return Row(ref=ref, kind=kind, label=label, data={'isMeta': True} if meta else {})

        prompt, reply = row('P', 'user', 'prompt'), row('R', 'assistant', 'reply')
        for name, rows, handles, expected in (
            ('a queued steer, then its reply rewound away', [prompt, row('T', 'assistant', 'reply'),
             row('S', 'attachment', 'mid_turn'), reply], ['P', 'T'], 'T'),
            ('a joined prompt Claude doesn\'t offer, then a reply rewound away',
             [prompt, row('J', 'user', 'mid_turn', meta=True), reply], ['P'], 'J'),
            ('a rewind to a joined prompt', [prompt, row('A', 'attachment', 'injected'), row('J', 'user', 'mid_turn'),
             reply], ['P'], 'A'),
            ('nothing rewound', [prompt, row('S', 'attachment', 'mid_turn')], ['P'], None)):
            with self.subTest(name):
                self.assertEqual(tip(rows, handles), expected)

    def test_history_crosses_both_compactions_without_their_rows(self):
        """History is read across Claude's compactions and ours, leaving out every row a compaction added, recorded
        or not, and an install found later still gets its record; misreading either loses turns or feeds our
        summary back as the conversation."""
        r, ids = conversation()
        self.write_transcript(r.rows)
        # mv2 labels the rows after our boundary compaction, so they are left out even with no record of them.
        self.assertEqual([t.prompt.content['text'] for t in self.source().turns() if not t.dropped],
                         ['First task', 'Second', 'Third', 'Fourth', 'Fifth'])
        self.assertEqual(Store(self.agent_dir).installed(), [])
        install = self.save_payload(ids['built']['timestamp'].replace('+00:00', '+00:00'), 2,
                                    [{'stands_for': None}, {'stands_for': ids['answer5']['uuid']}])
        # The payload must predate its boundary.
        value = json.loads((self.agent_dir / 'compaction/installs' / f'{install}.json').read_text())
        value['created_at'] = (datetime.fromisoformat(ids['ours']['timestamp']) - timedelta(seconds=1)).isoformat()
        (self.agent_dir / 'compaction/installs' / f'{install}.json').write_text(json.dumps(value))
        source = self.source()
        every = source.turns()
        turns = [t for t in every if not t.dropped]
        self.assertEqual([t.prompt.content['text'] for t in turns], ['First task', 'Second', 'Third', 'Fourth', 'Fifth'])
        self.assertEqual([t.dropped for t in every if t.dropped], ['the display-only command /compact'] * 2)
        first = turns[0]
        # A call and its result are one leaf, so no merge can separate them (v1's auto_merge_tool_pairs);
        # thinking is no leaf at all.
        self.assertEqual([leaf.kind for leaf in first.leaves], ['asst_text', 'tool_exchange', 'asst_text'])
        self.assertEqual(first.leaves[1].refs, (ids['use']['uuid'], ids['result']['uuid']))
        self.assertEqual(first.leaves[1].preview, 'Bash(ls) -> a.txt b.txt')
        # Its size is kept for the size before compaction: each response's output less its visible text,
        # shared by signature length (298, then 124 and 374).
        self.assertEqual(first.omitted, 298 + 124 + 374)
        recorded = Store(self.agent_dir).installed()
        self.assertEqual(len(recorded), 1)
        self.assertEqual([row['uuid'] for row in recorded[0]['rows']], [ids['built']['uuid'], ids['copy']['uuid']])
        self.assertEqual(len(source.turns()), 7)
        self.assertEqual(len(Store(self.agent_dir).installed()), 1)

    def test_the_turns_summarize_from_here_replaced_are_read_from_their_own_rows(self):
        """Claude's "Summarize from here", used while tree compaction was off, leaves a summary this source never
        reads, so the turns it replaced would be missing from the next tree compaction without a word. mv2 keeps them
        on the history: each is read once and from its first rows (a tree built for it fits no others), also where
        the summary began at a row one of our installs wrote."""
        for name, installed in (('in a conversation never compacted', False), ('at a row our install wrote', True)):
            with self.subTest(name):
                r = Rows()

                def say(text, prompt, **fields):
                    asked = r.user(text, prompt, **fields)
                    answer = r.assistant(f'm{len(r.rows)}', {'type': 'text', 'text': f'{text}, answered'}, 5)
                    return asked, answer

                said = [say(text, f'p{text}') for text in ('One', 'Two', 'Three')]
                start = said[2][0]
                if installed:
                    self.save_payload((r.clock + timedelta(seconds=1)).isoformat(), 6, [{'stands_for': None}] * 6)
                    r.boundary()
                    start = [say(text, 'pc', origin=None) for text in ('One', 'Two', 'Three')][2][0]
                    r.command('/compact', 'pc')
                said.append(say('Four', 'pFour'))
                r.summarize_from(start, 'ps')
                said.append(say('Five', 'pFive'))
                self.assertEqual([(turn.prompt.refs, [leaf.refs for leaf in turn.leaves])
                                  for turn in self.read(r.rows) if not turn.dropped],
                                 [((asked['uuid'],), [(answer['uuid'],)]) for asked, answer in said])

    def test_claudes_own_boundary_is_never_read_as_one_of_ours_however_its_summary_is_stored(self):
        """claude-support, with multiverse#40: Claude 2.1.319 stored attachment rows between its boundary and its
        summary, and a boundary not followed at once by the summary read as an install of ours with no record, to be
        matched with an older payload or logged as a mismatch at every read. And a later compaction's summary must
        never make one of ours read as Claude's."""
        r = Rows()
        r.user('Task 0', 'p0')
        r.assistant('m0', {'type': 'text', 'text': 'did task 0'}, 5)
        r.boundary()  # Claude's own, as 2.1.319 stored it
        for kind in ('instructions', 'session_context', 'date'):
            r.add('attachment', attachment={'type': kind})
        r.user('This session is being continued...', 'px', isCompactSummary=True)
        r.user('Task 1', 'p1')
        r.assistant('m1', {'type': 'text', 'text': 'did task 1'}, 5)
        ours = r.boundary()
        r.add('attachment', attachment={'type': 'deferred_tools_delta', 'addedNames': ['X']})
        built = r.user('Task 0', 'p2', origin=None)
        copy = r.assistant('m1', {'type': 'text', 'text': 'did task 1'}, 0)
        r.boundary()  # a later Claude compaction, its summary straight under it
        r.user('This session is being continued...', 'px', isCompactSummary=True)
        found = transcript.unrecorded_boundaries(r.rows, set())
        self.assertEqual([item['boundary']['uuid'] for item in found], [ours['uuid']])
        self.assertEqual([row['uuid'] for row in found[0]['after']][:2], [built['uuid'], copy['uuid']])

    def test_a_turn_is_completed_only_once_claude_has_stored_its_end(self):
        """COMPACTION-3: a turn counts as completed only once Claude has stored its end (mv2's Turn.finished: its
        turn_duration row, or a later turn); otherwise it is counted, and built, by its tool call alone ("trees
        30/30"). The turn-end marker only says which turns storing() still waits for."""
        # Claude writes a turn's final reply and its turn_duration row after the Stop hooks ran: at the turn end
        # the turn can look like its tool call alone (one leaf, which would count as its own tree).
        r = Rows()
        first = r.user('first', 'p0')['uuid']
        r.assistant('m0', {'type': 'text', 'text': 'answer'}, 5)
        r.add('system', subtype='turn_duration', content='')
        second = r.user('run ls', 'p1')['uuid']
        r.assistant('m1', {'type': 'tool_use', 'id': 'tu1', 'name': 'Bash', 'input': {'command': 'ls'}}, 5)
        r.result('tu1', 'a b', 'p1')
        marker = str(int(r.clock.timestamp() * 1000) + 1000)
        source = self.source()
        self.write_transcript(r.rows)
        turns = source.turns()
        self.assertEqual([turn.id for turn in source.completed(turns, marker)], [first])
        self.assertTrue(source.storing(turns, marker))
        r.assistant('m2', {'type': 'text', 'text': 'done'}, 5)
        r.add('system', subtype='turn_duration', content='')
        self.write_transcript(r.rows)
        turns = source.turns()
        self.assertEqual([turn.id for turn in source.completed(turns, marker)], [first, second])
        self.assertFalse(source.storing(turns, marker))
        self.assertEqual([turn.id for turn in source.completed(turns, None)], [first, second])

    def test_prompts_claude_answered_together_are_one_turn_that_keeps_each_word_for_word(self):
        """mv2 reads prompts Claude answered in one request (queued while it was busy, notices delivered together, mv2's
        deliveries sent at once) as one turn. Every one stays a prompt, word for word and sent back as Claude stored it
        (the user, 2026-12-31): as leaves, a summary could shorten a lead's second instruction. Each turn also counts
        the turns mv2 made of it before, which carries what was built over (regroup.py)."""
        from multiverse.plugins import api

        def user(ref, label, text, source=None, **fields):
            return api.Row(cursor=ref, ref=ref, kind='user', label=label, turn='p', source=source,
                           data={'uuid': ref, 'type': 'user', 'message': {'role': 'user', 'content': text}, **fields})

        reply = api.Row(cursor='r', ref='r', kind='assistant', label='response', turn='p',
                        data={'uuid': 'r', 'type': 'assistant',
                              'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': 'done'}]}})
        steer = api.Row(cursor='s', ref='s', kind='attachment', label='mid_turn', turn='p',
                        data={'uuid': 's', 'type': 'attachment', 'attachment': {
                            'type': 'queued_command', 'prompt': 'also this', 'commandMode': 'prompt'}})
        for name, rows, prompts, leaves, pieces in (
                ('one prompt', [user('p', 'prompt', 'First'), reply], ['First'], ['done'], 1),
                ('a batch', [user('p', 'prompt', 'First'), user('j', 'mid_turn', 'Second'),
                             user('k', 'mid_turn', 'Third'), reply], ['First', 'Second', 'Third'], ['done'], 3),
                ('a steer after the reply stays a leaf', [user('p', 'prompt', 'First'), user('j', 'mid_turn', 'Second'),
                                                          reply, steer], ['First', 'Second'], ['done', 'also this'], 2),
                ('a prompt after the reply is no part of the prompt', [user('p', 'prompt', 'First'), reply,
                                                                       user('j', 'mid_turn', 'Later')],
                 ['First'], ['done', 'Later'], 1),
                ('a hidden firing was part of the turn before', [user('p', 'prompt', 'tick', 'schedule', isMeta=True),
                                                                reply], ['tick'], ['done'], 0),
                ('a visible firing was a turn already', [user('p', 'prompt', '/loop tick', 'schedule'), reply],
                 ['/loop tick'], ['done'], 1)):
            with self.subTest(name):
                [turn] = transcript.turns(rows, None, {'p': 'prompt'})
                self.assertEqual(([part['text'] for part in turn.prompt.content.get('parts', [turn.prompt.content])],
                                  [leaf.content.get('text') or leaf.content.get('prompt') for leaf in turn.leaves],
                                  turn.pieces), (prompts, leaves, pieces))
                messages = render.render([turn], {turn.id: list(turn.leaves)})['messages']
                self.assertEqual([m['text'] for m in messages if m['role'] == 'user'][:len(prompts)], prompts)

    def test_a_command_turn_reads_the_same_whether_its_caveat_comes_before_it_or_opens_it(self):
        """mv2 starts a local command's turn at Claude's caveat row (queued-turn-events), before at its <command-name>
        row with the caveat in the turn before. Taking the caveat for the command made every /model or /context a
        prompt the compacted conversation delivered; the caveat also tells a command Claude ran locally."""
        from multiverse.plugins import api

        def row(ref, turn, label, text, **fields):
            return api.Row(cursor=ref, ref=ref, kind='user', label=label, turn=turn,
                           data={'uuid': ref, 'type': 'user', 'message': {'role': 'user', 'content': text}, **fields})

        caveat = '<local-command-caveat>Caveat: generated by the user while running local commands.</local-command-caveat>'
        for command, args, expected in (
                ('/context', '', 'dropped'), ('/reload-plugins', '', 'local'), ('/rename', 'better', 'local'),
                ('/multiverse', 'inbox', 'kept')):
            named = f'<command-name>{command}</command-name>\n<command-args>{args}</command-args>'
            stdout = f'<local-command-stdout>{command} ran</local-command-stdout>'
            prompt = [row('p', 'p', 'prompt', 'Real work'),
                      api.Row(cursor='a', ref='a', kind='assistant', label='response', turn='p',
                              data={'uuid': 'a', 'type': 'assistant',
                                    'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': 'done'}]}})]
            layouts = {  # mv2's labels before and after the caveat opens the turn
                'before': (prompt + [row('v', 'p', 'meta', caveat, isMeta=True), row('c', 'c', 'command', named),
                                     row('o', 'c', 'command_output', stdout)], 'c'),
                'opens': (prompt + [row('v', 'v', 'command', caveat, isMeta=True), row('c', 'v', 'command_output', named),
                                    row('o', 'v', 'command_output', stdout)], 'v')}
            for layout, (rows, ident) in layouts.items():
                with self.subTest(command=command, layout=layout):
                    first, run = transcript.turns(rows, None, {'p': 'prompt', ident: 'command'})
                    self.assertEqual([leaf.content['text'] for leaf in first.leaves], ['done'])  # no caveat
                    # Before, a local command's caveat sits in the turn before, so a typed one may be a prompt.
                    outcome = 'kept' if expected == 'local' and layout == 'before' else expected
                    if outcome == 'kept':  # an inbox run with its output; a typed command as its prompt alone
                        self.assertIsNone(run.dropped)
                        self.assertEqual((run.prompt.content['text'], [leaf.content['text'] for leaf in run.leaves]),
                                         (named, [stdout] if command == '/multiverse' else []))
                    else:
                        self.assertEqual(run.dropped, f'the display-only command {command}')
        # Only the caveat stored yet (Claude writes the command row next): a local run, not a prompt of its text.
        rows = [row('v', 'v', 'command', caveat, isMeta=True)]
        self.assertEqual(transcript.turns(rows, None, {'v': 'command'})[0].dropped, 'the display-only command (unnamed)')
        # A caveat after the command row is the next command's: it doesn't make this one local.
        rows = [row('c', 'c', 'command', '<command-name>/rename</command-name>\n<command-args>better</command-args>'),
                row('v', 'c', 'meta', caveat, isMeta=True)]
        self.assertIsNone(transcript.turns(rows, None, {'c': 'command'})[0].dropped)

    def test_a_multiverse_run_claude_stored_without_its_subcommand_is_kept_when_the_model_saw_its_output(self):
        """Claude Code 2.1.332 stores "/multiverse inbox" as a bare /multiverse (no arguments), and sends its output to
        the model: dropping it as the catalog loses the messages the agent read, and the agent then denies them."""
        r = Rows()
        r.user('Reply with just: ok', 'p1')
        r.assistant('m1', {'type': 'text', 'text': 'ok'}, 5)

        def run(output, **stdout):  # as Claude Code 2.1.332 stores a mod command's run: the arguments are not kept
            r.add('system', subtype='local_command', content='<command-name>/multiverse</command-name>\n'
                  '            <command-message>multiverse</command-message>\n            <command-args></command-args>')
            r.add('system', subtype='local_command', content=f'<local-command-stdout>{output}</local-command-stdout>',
                  commandRun={'command': 'multiverse', 'args': '', 'plugin': 'multiverse'}, **stdout)
        read = 'multiverse: 1 unread inbox-only message (now marked read):\n• user (2026-11-27 19:36:12 UTC): the review moved'
        run(read)
        run('the catalog, shown only', isDisplayOnly=True)  # Claude sent the model nothing: still left out
        every = self.read(r.rows)
        self.assertEqual([t.dropped for t in every], [None, None, 'the display-only command /multiverse'])
        inbox = every[1]
        self.assertIn('/multiverse</command-name>', inbox.prompt.content['text'])
        self.assertEqual([leaf.content['text'] for leaf in inbox.leaves], [f'<local-command-stdout>{read}</local-command-stdout>'])

    def test_a_stored_row_is_the_message_an_install_delivered_only_as_that_message(self):
        """Which rows count as an install's, and so are left out of what GOAT reads: one wrongly counted drops a real
        row from every later compaction."""
        call = {'role': 'assistant', 'text': '', 'toolUses': [{'tool_use_id': 't1', 'tool': 'Bash', 'input': {}}]}
        text = {'role': 'user', 'text': '<<MV2 steer>>Message from worker: hello<</MV2>>', 'toolUses': []}
        user = lambda content, **fields: {'type': 'user', 'message': {'role': 'user', 'content': content}, **fields}
        use = {'type': 'assistant', 'message': {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 't1', 'name': 'Bash', 'input': {}}]}}
        result = user([{'type': 'tool_result', 'tool_use_id': 't1', 'content': 'ok'}])
        for name, row, message, expected in (
                ('the message itself', user(text['text']), text, True),
                ('its text as the mod unwrapped it', user('Message from worker: hello'), text, True),
                ('its tool call', use, call, True),
                ('a person\'s row', user('Message from worker: hello', origin={'kind': 'human'}), text, False),
                ('the wrong role', {'type': 'assistant', 'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': 'hello'}]}}, text, False),
                ('two messages stored as one', user(text['text'] + '\nand more'), text, False),
                ('a tool result where the message had text', result, text, False),
                ('another tool call', {**use, 'message': {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 't2', 'name': 'Bash', 'input': {}}]}}, call, False),
                ('nothing delivered there', user('hello'), None, False)):
            with self.subTest(name):
                self.assertIs(transcript.delivered(row, message), expected)

    def test_display_command_turns_are_dropped_and_every_other_turn_is_kept(self):
        """Which command turns are display-only (/compact, /context, /multiverse list or help, a command Claude ran
        locally) and which are conversation (inbox and send runs, a typed "/rename better" or "/compactly ..."), in
        both of Claude's storage formats; dropping a real turn loses it silently."""
        r = Rows()
        r.user('Real work', 'p1')
        r.assistant('m1', {'type': 'text', 'text': 'done'}, 5)
        r.user('/compact', 'p2')
        r.user('/compact keep the plan', 'p3')
        r.command('/context', 'p4')
        r.user('/rename better', 'p5')
        r.user('/compactly is not a command', 'p6')
        r.add('system', subtype='local_command', content='<command-name>/model</command-name>')
        r.user('<local-command-stdout>Set model</local-command-stdout>', None, isMeta=True)
        r.assistant('m2', {'type': 'text', 'text': 'after'}, 5)
        turns = self.read(r.rows)
        self.assertEqual([(t.prompt.content['text'][:20] if t.prompt else None, t.dropped) for t in turns],
                         [('Real work', None), (None, 'the display-only command /compact'),
                          (None, 'the display-only command /compact'), (None, 'the display-only command /context'),
                          ('/rename better', None), ('/compactly is not a ', None),
                          (None, 'the display-only command /model')])
        # A command's caveat is no conversation; a reply after commands joins the running prompt turn (mv2's rule).
        self.assertEqual([leaf.content['text'] for leaf in turns[0].leaves], ['done', 'after'])
        # /multiverse inbox and send runs are turns; its other forms are left out.
        r = Rows()
        r.user('Reply with just: ok', 'p1')
        r.assistant('m1', {'type': 'text', 'text': 'ok'}, 5)

        def run(args, output):  # as Claude Code 2.1.288 stores a mod command's run
            r.add('system', subtype='local_command', content='<command-name>/multiverse</command-name>\n'
                  f'            <command-message>multiverse</command-message>\n            <command-args>{args}</command-args>')
            r.add('system', subtype='local_command', content=f'<local-command-stdout>multiverse: {output}</local-command-stdout>')
        run('inbox', 'No unread inbox-only messages.')
        run('send worker hello there', 'Sent to worker as you (accepted).')
        run('list', 'commands/help: the catalog')
        run('help', 'Running help.')
        r.user('Explain this universe.', 'p2')  # the prompt /multiverse help submitted
        r.assistant('m2', {'type': 'text', 'text': 'It has a help command.'}, 5)
        every = self.read(r.rows)
        self.assertEqual([t.dropped for t in every if t.dropped],
                         ['the display-only command /multiverse list', 'the display-only command /multiverse help'])
        turns = [t for t in every if not t.dropped]
        self.assertEqual(len(turns), 4)
        inbox, send = turns[1], turns[2]
        self.assertIn('<command-args>inbox</command-args>', inbox.prompt.content['text'])
        self.assertEqual([leaf.content['text'] for leaf in inbox.leaves],
                         ['<local-command-stdout>multiverse: No unread inbox-only messages.</local-command-stdout>'])
        self.assertIn('<command-args>send worker hello there</command-args>', send.prompt.content['text'])
        self.assertIn('Sent to worker as you', send.leaves[0].content['text'])
        self.assertEqual(turns[3].prompt.content['text'], 'Explain this universe.')
        everything = ' '.join(leaf.content.get('text', '') for t in turns for leaf in [t.prompt, *t.leaves])
        self.assertNotIn('the catalog', everything)
        self.assertNotIn('Running help.', everything)
        # Delivered as recorded: the command, then its output, both from the person.
        messages = render.render([inbox], {inbox.id: list(inbox.leaves)})['messages']
        self.assertEqual([(m['role'], m['text']) for m in messages],
                         [('user', inbox.prompt.content['text']), ('user', inbox.leaves[0].content['text'])])
        # Claude 2.1.287 stored commands as user rows under a promptId: the same rule marks the turn.
        old = Rows()
        old.user('<command-name>/multiverse</command-name>\n<command-args>list</command-args>', 'q1')
        old.user('<local-command-stdout>the catalog</local-command-stdout>', 'q1')
        old.user('<command-name>/multiverse</command-name>\n<command-args>inbox</command-args>', 'q2')
        old.user('<local-command-stdout>No unread inbox-only messages.</local-command-stdout>', 'q2')
        old.user('/multiverse help', 'q3')
        old.user('/compact', 'q4')
        self.assertEqual([t.dropped for t in self.read(old.rows)],
                         ['the display-only command /multiverse list', None,
                          'the display-only command /multiverse help', 'the display-only command /compact'])

    def test_trees_built_under_the_old_turn_ids_survive_the_switch_to_mv2s(self):
        """Cached trees and failures were keyed by a prompt turn's promptId ('turn-0' before the first prompt);
        mv2's turn IDs are the prompt row's uuid ('preamble'). A missed move rebuilds every tree at the model's
        cost; one moved over a newer tree, or while an older builder still writes it, attaches the wrong tree."""
        r = Rows()
        for text in ('queued before any prompt', 'and another'):
            r.add('attachment', attachment={'type': 'queued_command', 'prompt': text, 'commandMode': 'prompt'})
        prompts = []
        for n in range(3):
            prompts.append(r.user(f'task {n}', f'p{n}')['uuid'])
            r.assistant(f'm{n}a', {'type': 'text', 'text': 'one'}, 5)
            r.assistant(f'm{n}b', {'type': 'text', 'text': 'two'}, 5)
        self.write_transcript(r.rows)
        store = Store(self.agent_dir)
        source = self.source()
        for turn in source.turns():  # trees as the old GOAT wrote them, under its IDs
            if len(turn.leaves) > 1:
                former = 'turn-0' if turn.id == 'preamble' else (source.rows_by_uuid[turn.prompt.refs[0]]['promptId'])
                record = json.loads(json.dumps(compaction('engine.model').tree_record(turn, Node(0, turn.leaves, 'S', 1))))
                write(store.tree_path(former), record)
        write(store.tree_path(prompts[1]), {'marker': 'built under the new ID'})  # p1's own tree already exists
        store.set_failure('p2', 'the model refused this merge')
        held = store.turn_lock('p2', 'an older builder')  # still building p2 under its old ID
        turns = {turn.id: turn for turn in self.source().turns()}
        self.assertFalse(store.tree_path('p0').exists() or store.tree_path('turn-0').exists())
        self.assertTrue(store.load_tree(turns[prompts[0]]))  # moved, and it still fits its turn
        self.assertTrue(store.load_tree(turns['preamble']))
        self.assertEqual(read(store.tree_path(prompts[1])), {'marker': 'built under the new ID'})
        self.assertFalse(store.tree_path('p1').exists())  # the older copy goes
        self.assertTrue(store.tree_path('p2').exists())  # left for the next read while the old builder holds it
        self.assertFalse(store.tree_path(prompts[2]).exists())
        self.assertIn(prompts[2], store.status()['failures'])
        self.assertNotIn('p2', store.status()['failures'])
        held.release()
        self.source().turns()
        self.assertTrue(store.load_tree(turns[prompts[2]]))
        self.assertFalse(store.tree_path('p2').exists())

    def test_moving_a_tree_to_its_new_id_never_replaces_one_a_builder_publishes_there(self):
        """The reviewer's race (PR B, finding 4): a builder of the new ID may publish its tree while an old one is being
        moved there; a move that holds only the old ID's lock then overwrites the newly paid tree with the stale one."""
        model = compaction('engine.model')
        store = Store(self.agent_dir)
        leaves = [model.Leaf('asst_text', ('a',), 1, content={'text': 'a'}), model.Leaf('asst_text', ('b',), 1, content={'text': 'b'})]
        old, fresh = model.Turn('old-id', None, leaves), model.Turn('new-id', None, [*leaves, model.Leaf('asst_text', ('c',), 1, content={'text': 'c'})])
        source, target = store.tree_path('old-id'), store.tree_path('new-id')
        replace, published = compaction('engine.store').os.replace, []

        def moving(src, dst, *rest, **options):  # at the move: a builder of the new ID tries to publish now
            if Path(src) == source and Path(dst) == target and not published:
                held = store.turn_lock('new-id', 'a builder of the new ID')
                published.append(held is not None)
                if held is not None:
                    with held:
                        store.save_tree(fresh, model.Node(0, fresh.leaves, 'the newly paid summary', 2))
            return replace(src, dst, *rest, **options)
        store.save_tree(old, model.Node(0, leaves, 'the stale summary', 2))
        with patch.object(compaction('engine.store').os, 'replace', side_effect=moving):
            store.rekey({'old-id': 'new-id'})
        self.assertEqual(published, [False])  # the move holds the new ID too: no builder publishes mid-move
        self.assertFalse(source.exists())
        # A builder already holding the new ID: the move waits for a later read, and the builder's tree stands.
        store.save_tree(old, model.Node(0, leaves, 'the stale summary', 2))
        target.unlink()
        with store.turn_lock('new-id', 'a builder of the new ID'):
            store.rekey({'old-id': 'new-id'})
            self.assertTrue(source.exists())
            self.assertFalse(target.exists())
            store.save_tree(fresh, model.Node(0, fresh.leaves, 'the newly paid summary', 2))
        store.rekey({'old-id': 'new-id'})
        self.assertTrue(store.load_tree(fresh))
        self.assertFalse(source.exists())

    def test_parallel_tool_calls_each_pair_with_their_result(self):
        """Claude links parallel tool results as branches (v1's reader lost them, baa41ec); each call must still
        pair with its own result into one leaf, or a summary loses its outputs."""
        r = Rows()
        r.user('Run three', 'p1')
        calls = [r.assistant('m1', {'type': 'tool_use', 'id': f'tu{n}', 'name': 'Bash', 'input': {'command': f'c{n}'}}, 9)
                 for n in range(3)]
        for n in (2, 0, 1):  # each result hangs off its own call; the last one continues the chain
            r.parent = calls[n]['uuid']
            r.result(f'tu{n}', f'out{n}', 'p1')
        r.assistant('m2', {'type': 'text', 'text': 'done'}, 3)
        turns = self.read(r.rows)
        self.assertEqual([leaf.preview for leaf in turns[0].leaves],
                         ['Bash(c0) -> out0', 'Bash(c1) -> out1', 'Bash(c2) -> out2', 'done'])


def describe(message):
    """A built message in a word: its text, its tool, or its result."""
    if message.get('toolResults'):
        return 'result:' + message['toolResults'][0]['text']
    return message['toolUses'][0]['tool'] if message['toolUses'] else message['text']


class RenderTest(unittest.TestCase):
    def test_every_message_is_one_nonempty_block_and_thinking_is_left_out(self):
        """Each built message is one block the API accepts: no thinking (its signatures cannot be rebuilt), an exchange
        as its call then its result, and an empty prompt given v1's placeholder text."""
        Turn = compaction('engine.model').Turn
        prompt = Leaf('user_text', ('p',), 2, content={'text': 'Do it'})
        thinking = Leaf('thinking', ('t',), 50, content={'text': ''})
        use = Leaf('tool_use', ('use',), 10, content={'tool_use_id': 'tu1', 'name': 'Bash', 'input': {'command': 'ls'}})
        result = Leaf('tool_result', ('res',), 20, content={'tool_use_id': 'tu1', 'text': 'a b', 'is_error': False})
        text = Leaf('asst_text', ('x',), 3, content={'text': 'done'})
        summary = Node(0, [thinking, use, result], 'I listed the files.', 5)
        turns = [Turn('one', prompt, [thinking, use, result, text]), Turn('two', None, [thinking, use, result])]
        payload = render.render(turns, {'one': [summary, text], 'two': [thinking, use, result]})
        self.assertEqual(payload['messages'], [
            {'role': 'user', 'text': 'Do it', 'toolUses': []},
            {'role': 'assistant', 'text': 'I listed the files.', 'toolUses': []},
            {'role': 'assistant', 'text': 'done', 'toolUses': []},
            {'role': 'assistant', 'text': '', 'toolUses': [{'tool_use_id': 'tu1', 'tool': 'Bash', 'input': {'command': 'ls'}}]},
            {'role': 'user', 'text': '', 'toolUses': [], 'toolResults': [{'tool_use_id': 'tu1', 'text': 'a b', 'isError': False}]}])
        self.assertNotIn('keep', json.dumps(payload))
        self.assertEqual(payload['sources'], [{'stands_for': None}] * 5)
        self.assertEqual((payload['count'], payload['built'], payload['dropped']), (5, 5, 1))
        # A tool exchange (one leaf) is delivered as its call, then its result.
        exchanges = [Leaf('tool_exchange', (f'u{n}', f'r{n}'), 9, content={
            'tool_use_id': n, 'name': 'Bash', 'input': {'command': n}, 'result_text': f'out {n}', 'is_error': n == 'b'})
            for n in 'ab']
        messages = render.render([Turn('t', None, exchanges)], {'t': exchanges})['messages']
        self.assertEqual(messages, [
            {'role': 'assistant', 'text': '', 'toolUses': [{'tool_use_id': 'a', 'tool': 'Bash', 'input': {'command': 'a'}}]},
            {'role': 'user', 'text': '', 'toolUses': [], 'toolResults': [{'tool_use_id': 'a', 'text': 'out a', 'isError': False}]},
            {'role': 'assistant', 'text': '', 'toolUses': [{'tool_use_id': 'b', 'tool': 'Bash', 'input': {'command': 'b'}}]},
            {'role': 'user', 'text': '', 'toolUses': [], 'toolResults': [{'tool_use_id': 'b', 'text': 'out b', 'isError': True}]}])
        # Images are noted, and a prompt with no text gets v1's placeholder.
        prompt = Leaf('user_text', ('p',), 3000, content={'text': 'Look', 'images': 2}, images=2990)
        shown = Leaf('user_text', ('s',), 1600, content={'text': '', 'images': 1}, images=1600)
        payload = render.render([Turn('t', prompt, [shown]), Turn('u', Leaf('user_text', ('q',), 0, content={'text': ''}), [])],
                                {'t': [shown], 'u': []})
        self.assertEqual([m['text'] for m in payload['messages']], [
            'Look\n\n_[2 image(s) omitted to fit compaction budget]_', '_[1 image(s) omitted to fit compaction budget]_',
            '_(no user prompt for this turn)_'])


    def test_span_summaries_come_first_and_a_summary_run_sees_each_turn_as_a_compaction_keeps_it(self):
        """Summaries of the oldest turns are delivered first, each one row the install record counts (a miscount
        loses the install record); and a summary run is shown each turn as its prompt and its root, so it
        summarizes what a compaction keeps."""
        Turn, Part = compaction('engine.model').Turn, compaction('engine.protocol').Part
        heading = 'Summary of turns 1–100 of this conversation:\n\nThe user asked for a list.'
        exchange = Leaf('tool_exchange', ('u', 'r'), 10, content={'tool_use_id': 'tu1', 'name': 'Bash',
                                                                  'input': {'command': 'ls'}, 'result_text': 'a b'})
        text = Leaf('asst_text', ('x',), 3, content={'text': 'done'})
        one = Turn('one', Leaf('user_text', ('p',), 2, content={'text': 'Do it'}), [exchange, text])
        one.root = Node(0, [exchange, text], 'I listed the files.', 5)
        two = Turn('two', Leaf('user_text', ('q',), 1, content={'text': 'And now?'}), [exchange])
        two.root = exchange
        payload = render.render([one], {'one': [one.root]}, [heading])
        self.assertEqual(payload['messages'], [{'role': 'user', 'text': heading, 'toolUses': []},
                                               {'role': 'user', 'text': 'Do it', 'toolUses': []},
                                               {'role': 'assistant', 'text': 'I listed the files.', 'toolUses': []}])
        self.assertEqual((payload['count'], payload['built']), (3, 3))
        messages = merge.summary_messages([Part(text=heading), Part(turn=one), Part(turn=two)])
        self.assertEqual([(m.role, [block.text for block in m.blocks]) for m in messages][:4],
                         [('user', [heading]), ('user', ['Do it']), ('assistant', ['I listed the files.']),
                          ('user', ['And now?'])])
        self.assertEqual(messages[4].role, 'assistant')
        self.assertIn('Tool call: `Bash`', messages[4].blocks[0].text)  # a single-leaf turn's root is its leaf
        self.assertIn('a b', messages[4].blocks[0].text)
    def test_every_tool_call_is_answered_before_anything_follows(self):
        """Every call is answered by its result, or v1's placeholder when one side was summarized, before anything else
        follows; a broken order makes every later request of the compacted session fail."""
        Turn = compaction('engine.model').Turn
        use = Leaf('tool_use', ('use',), 10, content={'tool_use_id': 'tu1', 'name': 'mcp:odd name', 'input': {}})
        result = Leaf('tool_result', ('res',), 20, content={'tool_use_id': 'tu1', 'text': 'a b', 'is_error': False})
        later = Leaf('asst_text', ('x',), 3, content={'text': 'done'})
        turn = Turn('t', None, [use, result, later])
        calls = render.render([turn], {'t': [use, Node(0, [result, later], 'I saw two files.', 4)]})['messages']
        self.assertEqual([describe(m) for m in calls], ['mcp_odd_name', 'result:(result summarized)', 'I saw two files.'])
        results = render.render([turn], {'t': [Node(0, [use], 'I listed.', 2), result, later]})['messages']
        self.assertEqual([describe(m) for m in results], ['I listed.', 'summarized_tool', 'result:a b', 'done'])
        self.assertEqual(results[1]['toolUses'][0]['tool_use_id'], 'tu1')
        # A batch of calls.
        uses = [Leaf('tool_use', (f'u{n}',), 5, content={'tool_use_id': n, 'name': 'Bash', 'input': {}}) for n in 'abc']
        results = [Leaf('tool_result', (f'r{n}',), 5, content={'tool_use_id': n, 'text': n, 'is_error': False}) for n in 'cab']
        a, b, c = uses
        rc, ra, rb = results
        end = Leaf('asst_text', ('end',), 5, content={'text': 'end'})
        turn = Turn('t', None, [*uses, *results, end])

        def shape(frontier):
            return [describe(m) for m in render.render([turn], {'t': frontier})['messages']]
        # A summary inside the batch waits for the raw results of its calls.
        self.assertEqual(shape([a, b, Node(0, [c, rc], 'S', 1), ra, rb, end]),
                         ['Bash', 'Bash', 'result:a', 'result:b', 'S', 'end'])
        # A raw result whose call was summarized waits too, then gets its placeholder call.
        self.assertEqual(shape([a, Node(0, [b, c], 'S', 1), rc, ra, rb, end]),
                         ['Bash', 'result:a', 'S', 'summarized_tool', 'result:c', 'summarized_tool', 'result:b', 'end'])
        # Calls whose results were summarized are answered once the raw ones have followed.
        self.assertEqual(shape([a, b, c, Node(0, [rc, ra], 'S', 1), rb, end]),
                         ['Bash', 'Bash', 'Bash', 'result:b', 'result:(result summarized)', 'result:(result summarized)',
                          'S', 'end'])


class MergeTest(Fixture):
    def test_a_reply_is_read_as_a_merge_and_a_failed_run_as_the_merge_error_of_its_kind(self):
        """The failure kind decides the retry policy: a usage limit read as a rate limit spins, a rate limit read as a
        failure gives up, and an unusable reply must say so; mv2 tells the kinds apart, GOAT maps them."""
        self.assertEqual(merge.parse('Sure.\n```json\n{"start": 1, "end": 3, "summary": "x"}\n```'),
                         merge.Merge(1, 3, 'x'))
        for reply in ('no json here', '{"start": 0}'):
            with self.subTest(reply=reply), self.assertRaises(MergeError) as caught:
                merge.parse(reply)
            self.assertEqual(caught.exception.kind, 'invalid')

        class Source:  # a source whose run fails as mv2 says, or answers
            rows, order, rows_by_uuid = {}, [], {}

            def __init__(self, outcome):
                self.outcome = outcome

            def run_images(self):
                return False

            def run_effort(self, model, effort):
                return effort

            def run_once(self, messages, **request):
                if isinstance(self.outcome, Exception):
                    raise self.outcome
                return self.outcome
        from multiverse.plugins import api
        turn = compaction('engine.model').Turn('t', None, [Leaf('asst_text', ('a',), 1, content={'text': 'a'}),
                                                            Leaf('asst_text', ('b',), 1, content={'text': 'b'})])
        for kind, expected in (('rate_limit', 'rate_limit'), ('usage_limit', 'usage_limit'), ('refused', 'refused'),
                               ('too_long', 'cannot_run'), ('invalid_request', 'cannot_run'),
                               ('unavailable', 'cannot_run'), ('cancelled', 'cancelled'), ('timeout', 'failed'),
                               ('a later kind', 'failed')):
            with self.subTest(kind=kind), self.assertRaises(MergeError) as caught:
                merge.run(Source(api.RunError('it says why', kind=kind, retry_after=7)), turn, list(turn.leaves),
                          config.Builder(model='sonnet'))
            self.assertEqual((caught.exception.kind, caught.exception.retry_after), (expected, 7))
        with self.assertRaises(MergeError) as caught:
            merge.run(Source(api.Reply(text='[reasoning_extraction]', stop='refusal')), turn, list(turn.leaves),
                      config.Builder(model='sonnet'))
        self.assertEqual((caught.exception.kind, caught.exception.flagged), ('refused', None))
        # Claude Code's words when the model's safeguards flag a request, as the user saw them (2026-12-03): the
        # notice names the safeguards instead of quoting Claude Code's advice to rephrase in a new session.
        said = ("API Error: Sonnet 5.5's safeguards flagged this message (https://www.anthropic.com/legal/aup). This "
                "sometimes happens with safe, normal conversations. Claude Code can't respond to this message with "
                "Sonnet 5.5. Try rephrasing the request in a new session or change your model.")
        with self.assertRaises(MergeError) as caught:
            merge.run(Source(api.RunError(said, kind='refused')), turn, list(turn.leaves), config.Builder(model='sonnet'))
        self.assertEqual((caught.exception.kind, caught.exception.flagged), ('refused', 'Sonnet 5.5'))

    def test_a_compaction_stored_between_the_two_reads_is_never_read_half(self):
        """The PR B reviewer's recheck: GOAT read its turn list and its rows in two reads, and took the summary from
        the first; Claude storing its compaction in between left a turn list without the summary and rows with it,
        so the only record of the history before was dropped (COMPACTION-8 again), and verify() saw nothing amiss.
        Both reads are now of one history, the one the first page fixed; and an agent appending while GOAT reads
        (without a requested tip the newest row moves) must not make every read start over and fail."""
        before = Rows()
        before.add('custom-title', customTitle='starting')
        path = self.write_transcript(before.rows)
        source = self.source()
        newer = Rows()
        newer.add('system', subtype='compact_boundary', chained=False, logicalParentUuid=str(uuid4()),
                  compactMetadata={'trigger': 'manual', 'preservedMessages': {'uuids': []}})
        newer.add('user', isCompactSummary=True, message={'role': 'user', 'content': 'ONLY HISTORICAL CONTEXT'})
        newer.user('New task', 'p1')
        newer.assistant('m1', {'type': 'text', 'text': 'new answer'}, 5)
        real, stored = source.agent.transcript_turns, []

        def turns(*args, **options):  # Claude stores its compaction right after the turn list is read
            page = real(*args, **options)
            if not stored:
                with path.open('a') as out:
                    out.write(''.join(json.dumps(row) + '\n' for row in newer.rows))
                stored.append(True)
            return page
        offered = [{'handle': row['uuid'], 'role': row['type']} for row in newer.rows if row['type'] in ('user', 'assistant')]
        with patch.object(source.agent, 'transcript_turns', side_effect=turns):
            found = source.turns(offered)  # the history before it lacks the live messages, so it is read from them
        source.verify(offered)
        payload = source.render(found, {turn.id: list(turn.leaves) for turn in found}, offered, set())
        self.assertIn('ONLY HISTORICAL CONTEXT', json.dumps(payload))
        # An agent at work: a row stored during every read, without a requested tip (the background builder).
        appended = Rows()
        appended.parent = newer.parent

        def working(*args, **options):
            page = real(*args, **options)
            with path.open('a') as out:
                out.write(json.dumps(appended.assistant(f'w{len(appended.rows)}', {'type': 'text', 'text': 'more'}, 5)) + '\n')
            return page
        with patch.object(source.agent, 'transcript_turns', side_effect=working):
            self.assertTrue(source.turns())  # never "kept changing": both reads are of the history the first page fixed

    def test_a_read_mv2_refuses_for_a_moment_is_tried_again_and_a_lasting_refusal_fails_at_once(self):
        """Found live: mv2 refuses a transcript read while any agent's session record is being written (its reader
        never waits for that lock) and says so (TranscriptUnavailable.retry); GOAT failed idle and automatic
        compactions on that first refusal. A refusal mv2 calls temporary is read again for up to 60 s by a patient
        read; one it doesn't, one that outlasts that, or any for a one-shot read (a status refresh) fails with mv2's
        reason, and a cancel stops the waiting at once."""
        from multiverse.plugins import api
        r = Rows()
        r.user('Task', 'p1')
        r.assistant('m1', {'type': 'text', 'text': 'done'}, 5)
        self.write_transcript(r.rows)
        module = compaction('sources.claude')
        busy = lambda: api.TranscriptUnavailable('Native conversation ownership is updating; retry shortly', retry=True)
        lasting = lambda: api.TranscriptUnavailable('Native session records cannot be read reliably', retry=False)
        for name, call, refusals, patient, cancel, error in (
                ('turn list busy once', 'transcript_turns', [busy()], True, False, None),
                ('rows busy twice', 'transcript_rows', [busy(), busy()], True, False, None),
                ('busy throughout', 'transcript_turns', [busy()] * 1000, True, False, 'updating; retry shortly'),
                ('lasting refusal', 'transcript_turns', [lasting()], True, False, 'cannot be read reliably'),
                ('one-shot read', 'transcript_turns', [busy()], False, False, 'updating; retry shortly'),
                ('cancelled while waiting', 'transcript_turns', [busy()] * 1000, True, True, 'cancelled')):
            with self.subTest(name):
                source = self.source()
                real, left, clock, waits = getattr(source.agent, call), list(refusals), [0.0], []

                def read(*args, **options):
                    if left:
                        raise left.pop(0)
                    return real(*args, **options)

                def wait(event, seconds):
                    waits.append(seconds)
                    clock[0] += seconds
                    if cancel and len(waits) == 2:
                        source.cancel()  # as install's Ctrl-C handler does
                    return event.is_set()
                with patch.object(source.agent, call, side_effect=read), \
                        patch.object(module, '_wait', side_effect=wait, create=True), \
                        patch.object(module, '_clock', side_effect=lambda: clock[0], create=True):
                    if error is None:
                        self.assertIn('Task', json.dumps([t.prompt.content for t in source.turns()]))
                        self.assertEqual(len(waits), len(refusals))
                        continue
                    with self.assertRaises(Exception) as caught:
                        source.turns(patient=patient)
                    self.assertIn(error, str(caught.exception))
                    if cancel:
                        self.assertIsInstance(caught.exception, compaction('engine.build').Cancelled)
                        self.assertEqual(len(waits), 2)  # stopped at the cancel, not at the deadline
                    elif name == 'busy throughout':
                        self.assertIsInstance(caught.exception, TranscriptError)
                        self.assertLessEqual(sum(waits), module.BUSY_SECONDS)
                        self.assertGreater(sum(waits), 1)
                    else:
                        self.assertIsInstance(caught.exception, TranscriptError)
                        self.assertEqual(waits, [])  # nothing to wait for

    def test_a_compaction_waits_out_a_busy_moment_once_and_a_cancel_ends_the_wait(self):
        """The reviewer's probes: a compaction refused throughout waited its 60 s, then its failure's status refresh
        waited 60 s more before Claude's hook got an answer; and a cancel (install's Ctrl-C handler) didn't stop the
        waiting, so it ended "busy", not cancelled. The refresh reads once and keeps the last counts on the status
        line, with "/compact failed" after a failure and without it after a cancel (qa-compaction: an Esc showed
        "/compact failed")."""
        from multiverse.plugins import api
        from contextlib import contextmanager
        import signal
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        module = compaction('sources.claude')
        Store(self.agent_dir).set_counts({'trees': 4, 'turns': 5, 'missing': 1})
        item = self.agent_dir / 'status-items' / 'compaction.txt'
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                Store(self.agent_dir).set_compact_failed(False)
                clock, events, stop = [0.0], [], []

                @contextmanager
                def signals(handler):
                    stop.append(handler)
                    yield

                def wait(event, seconds):
                    clock[0] += seconds
                    if cancel and stop:
                        stop.pop()(signal.SIGINT, None)
                    return event.is_set()
                busy = api.TranscriptUnavailable('Native conversation ownership is updating; retry shortly', retry=True)
                with patch.object(api.Agent, 'transcript_turns', side_effect=busy), \
                        patch.object(module, '_wait', side_effect=wait, create=True), \
                        patch.object(module, '_clock', side_effect=lambda: clock[0], create=True), \
                        patch.object(entry, '_signals', side_effect=signals):
                    code = entry.install(str(self.agent_dir), {'trigger': 'manual'}, events.append)
                self.assertEqual(code, 1)
                if cancel:
                    self.assertEqual(events[-1], {'event': 'cancelled'})  # its own event: the hook decides
                    self.assertLess(clock[0], 3)
                else:
                    self.assertIn('updating; retry shortly', events[-1]['message'])
                    self.assertLessEqual(clock[0], module.BUSY_SECONDS)  # one wait, not one per read
                # A cancel the person chose is no failed /compact; a refused read is.
                self.assertEqual(item.read_text(), 'trees 4/5\n' if cancel else 'trees 4/5 · /compact failed\n')

    def test_the_command_waits_for_its_tree_count_as_it_does_for_its_plan(self):
        """mv2 compaction AGENT printed "trees": null beside a right plan on the first read of a large conversation
        (qa-compaction, 8 of 27): its count gave up at the first busy moment, which a script reads as compaction off."""
        from multiverse.plugins import api
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        self.write_transcript(conversation()[0].rows)
        read, busy = api.Agent.transcript_turns, [api.TranscriptUnavailable('updating; retry shortly', retry=True)]

        def turns(agent, **request):
            if busy:
                raise busy.pop()
            return read(agent, **request)
        with patch.object(api.Agent, 'transcript_turns', turns), \
                patch.object(compaction('sources.claude'), '_wait', return_value=False):
            result = compaction('command').run(self.root, agent=self.agent_dir.name, plan=True)
        self.assertEqual((result['trees'], result['trees_missing']), (3, 1))  # of the 4 finished turns

    def test_a_refresh_someone_waits_on_never_waits_for_a_status_waiting_out_a_busy_transcript(self):
        """The reviewer's recheck: a patient status (settle, the worker) holds the publishing lock while it waits out
        a busy transcript for up to 60 s, so install's failure refresh, or the hook's under its 15 s limit, waited
        for that lock instead of reading once. It now answers with the last counts at once."""
        from contextlib import nullcontext
        from threading import Event, Thread
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        directory = str(self.agent_dir)
        agent = entry._agent(directory)
        patient_read, release, failed, finished = (Event() for _ in range(4))
        result = []

        def counts(agent, marker=None, patient=False):
            if patient:
                patient_read.set()
                release.wait(5)
            return {'trees': 1, 'turns': 1, 'missing': 0}

        def install():
            try:
                result.append(entry.install(directory, {'trigger': 'manual'},
                                            lambda event: event['event'] == 'failed' and failed.set()))
            finally:
                finished.set()
        background = Thread(target=lambda: entry.status(agent, emit=lambda event: None, patient=True))
        foreground = Thread(target=install)
        with patch.object(entry, 'counts', side_effect=counts), \
                patch.object(entry, '_signals', return_value=nullcontext()), \
                patch.object(entry, 'compact', side_effect=pipeline.CompactionError('offline failure')):
            background.start()
            try:
                self.assertTrue(patient_read.wait(2), 'the patient status never reached its read')
                foreground.start()
                self.assertTrue(failed.wait(2), 'the install never reported its failure')
                answered_while_held = finished.wait(1)
            finally:
                release.set()
                background.join(5)
                if foreground.ident is not None:
                    foreground.join(5)
        self.assertFalse(background.is_alive() or foreground.is_alive())
        self.assertEqual(result, [1])
        self.assertTrue(answered_while_held, "the install waited for the patient status's publishing lock")

    def test_a_failed_compaction_shows_on_the_status_line_whenever_a_waiting_status_writes_its_item(self):
        """The reviewer's recheck: a refresh that finds the publishing lock held answered with the last counts and
        wrote no item, so a /compact that failed while a background status held the lock, after that status had
        written its item, left the old item without "/compact failed" until some later refresh."""
        from threading import Event, Thread
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        item = self.agent_dir / 'status-items' / 'compaction.txt'
        for pause in ('before it writes the item', 'after it writes the item'):
            with self.subTest(pause):
                agent = entry._agent(str(self.agent_dir))
                Store(self.agent_dir).set_compact_failed(False)
                held, release = Event(), Event()
                real_show, real_set = entry.show, Store.set_counts

                def show(*args, **options):
                    real_show(*args, **options)
                    if pause == 'after it writes the item' and threading_name() == 'holder':
                        held.set()
                        release.wait(3)

                def set_counts(store, counts):
                    if pause == 'before it writes the item' and threading_name() == 'holder':
                        held.set()
                        release.wait(3)
                    return real_set(store, counts)
                holder = Thread(target=lambda: entry.status(agent, emit=lambda event: None, patient=True), name='holder')
                with patch.object(entry, 'show', side_effect=show), patch.object(Store, 'set_counts', set_counts), \
                        patch.object(entry, 'counts', return_value={'trees': 4, 'turns': 5, 'missing': 1}):
                    holder.start()
                    try:
                        self.assertTrue(held.wait(2), 'the background status never got there')
                        agent.store.set_compact_failed(True)  # a /compact fails now: its refresh, then the hook's
                        entry.status(agent, emit=lambda event: None, compact_failed=True)
                        entry.status(agent, emit=lambda event: None)
                    finally:
                        release.set()
                        holder.join(3)
                self.assertFalse(holder.is_alive())
                self.assertEqual(item.read_text(), 'trees 4/5 · /compact failed\n')

    def test_a_cancel_during_the_workers_read_ends_it_quietly(self):
        """The reviewer's recheck: the worker's read now waits out a busy transcript and a cancel stops it, but that
        read sat outside the worker's cancellation handling, so a cancel there raised out of the helper."""
        from contextlib import contextmanager
        from multiverse.plugins import api
        import signal
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        module = compaction('sources.claude')
        stop = []

        @contextmanager
        def signals(handler):
            stop.append(handler)
            yield

        def wait(event, seconds):
            stop.pop()(signal.SIGINT, None)
            return event.is_set()
        busy = api.TranscriptUnavailable('Native conversation ownership is updating; retry shortly', retry=True)
        with patch.object(api.Agent, 'transcript_turns', side_effect=busy), \
                patch.object(module, '_wait', side_effect=wait, create=True), \
                patch.object(entry, '_signals', side_effect=signals):
            self.assertEqual(entry.worker(str(self.agent_dir)), 0)

    def test_a_response_of_parallel_tool_calls_merges_as_claude_replays_it(self):
        """COMPACTION-9: Claude stores one response of parallel calls as one row per call, their results interleaved as
        they streamed in and the links forked; passed in that order the run refused the turn, so it could never be
        built, and every later /compact failed. GOAT passes every row of the response; mv2 lays it out."""
        r = Rows()
        r.user('Read four chunks', 'p1')
        prompt = r.parent
        calls = {}

        def call(n, parent):
            r.parent = parent
            calls[n] = r.assistant('m1', {'type': 'tool_use', 'id': f'tu{n}', 'name': 'Read', 'input': {'offset': n}}, 9)['uuid']

        def result(n, parent):
            r.parent = parent
            return r.result(f'tu{n}', f'chunk {n}', 'p1')['uuid']
        call(1, prompt)
        call(2, calls[1])
        first = result(1, calls[1])
        call(3, first)
        result(2, calls[2])
        call(4, calls[3])
        result(3, calls[3])
        last = result(4, calls[4])
        r.parent = last
        r.assistant('m2', {'type': 'text', 'text': 'the last line'}, 5)
        self.write_transcript(r.rows)
        source = self.source()
        turn = source.turns()[0]
        self.assertEqual([leaf.kind for leaf in turn.leaves], ['tool_exchange'] * 4 + ['asst_text'])  # all four read
        result = source.merge(turn, list(turn.leaves), config.Builder(model='sonnet', effort='low'))
        self.assertEqual(result, merge.Merge(0, 2, 'I handled two steps.'))
        # As Claude replays a response: its four calls together, then their results, then the next response.
        self.assertEqual(self.calls()[-1]['kinds'][:10], ['user', *['assistant'] * 4, *['user'] * 4, 'assistant'])

    def test_a_turn_holding_a_message_that_arrived_mid_turn_merges_with_it(self):
        """A message that reaches a busy agent (another agent's, or one the user typed) is stored as a queued_command
        attachment inside the running turn; GOAT keeps it as conversation, and a run that refused the row could build
        no such turn, so every later /compact failed with it. Since mv2 submits a steer as the user (prompt.submit,
        wait: false; claude-support measured the rows on Claude 2.1.337), only the attachment's origin changes, and
        Claude adds a queue-operation row with no uuid: still one turn, the message where it arrived (the user's
        choice to keep mid-turn messages in their turn)."""
        steers = {'a peer message': {'origin': {'kind': 'peer', 'msg_id': 'm-1'}},
                  "a steer mv2 submits as the user": {
                      'origin': {'kind': 'plugin', 'name': 'multiverse', 'asUser': True}, 'source_uuid': 's-1',
                      'delivery_id': 'd-1', 'timestamp': '2026-12-06T10:00:00Z', 'sentAs': 'system'}}
        for name, extra in steers.items():
            with self.subTest(name):
                r = Rows()
                r.user('Check the build', 'p1')
                r.assistant('m1', {'type': 'tool_use', 'id': 'tu1', 'name': 'Bash', 'input': {'command': 'make'}}, 9)
                r.result('tu1', 'built', 'p1')
                r.add('attachment', attachment={'type': 'queued_command', 'prompt': 'Message from tui: run the tests too',
                                                'commandMode': 'prompt', **extra})
                r.rows.append({'type': 'queue-operation', 'operation': 'remove', 'reason': 'absorbed_mid_turn',
                               'content': 'Message from tui: run the tests too', 'sessionId': r.rows[0].get('sessionId')})
                r.assistant('m2', {'type': 'text', 'text': 'Built, and the tests pass.'}, 5)
                self.write_transcript(r.rows)
                source = self.source()
                [turn] = source.turns()
                self.assertEqual([leaf.kind for leaf in turn.leaves], ['tool_exchange', 'user_text', 'asst_text'])
                self.assertEqual(turn.leaves[1].content['text'], 'Message from tui: run the tests too')
                self.assertIsInstance(source.merge(turn, list(turn.leaves), config.Builder(model='sonnet', effort='low')),
                                      merge.Merge)
                # The message goes to Claude where it arrived, as Claude replays it.
                self.assertEqual(self.calls()[-1]['kinds'][:5], ['user', 'assistant', 'user', 'attachment', 'assistant'])

    def test_a_merge_runs_claude_over_a_synthetic_session_it_then_deletes(self):
        """A merge runs once through mv2 with v1's context and instruction, the harness's env but never the agent's
        MV2_* identity, and leaves nothing behind (baa41ec, 632aebf); fragile because the context GOAT builds is what
        the merge model reads, and a wrong one summarizes the wrong thing without failing."""
        harness = self.root / 'harnesses/claude/harness.json'
        value = json.loads(harness.read_text())
        value['settings']['env'] = {'ANTHROPIC_BASE_URL': 'https://gateway.example', 'CLAUDE_EFFORT': 'max',
                                    'CLAUDE_CODE_MAX_RETRIES': '9'}
        write(harness, value)
        r, _ = conversation()
        rows = [row for row in r.rows[:12]]
        self.write_transcript(rows)
        source = self.source()  # reads the harness through the plugin API (harness_info().settings)
        turn = source.turns()[0]
        builder = config.Builder(model='sonnet', effort='low', transport_retries=2)
        with patch.dict(os.environ, {'MV2_AGENT_ID': 'leak', 'CLAUDECODE': '1'}):
            result = source.merge(turn, list(turn.leaves), builder)
        self.assertEqual(result, merge.Merge(0, 2, 'I handled two steps.'))
        call = self.calls()[-1]
        argv = call['argv']
        sonnet = source.agent.universe.harness('claude').check('sonnet').model  # mv2 resolves the alias
        self.assertEqual(argv[argv.index('--model') + 1], sonnet)
        self.assertEqual(argv[argv.index('--effort') + 1], 'low')
        self.assertEqual(argv[argv.index('--tools') + 1], '')
        self.assertEqual(argv[argv.index('--system-prompt') + 1], merge.SYSTEM_PROMPT)
        self.assertIn('--strict-mcp-config', argv)
        self.assertIn('--no-session-persistence', argv)
        self.assertEqual(call['mv2'], [])
        # The builder reaches the same endpoint as the agent; its own effort and retries still decide.
        self.assertEqual(call['endpoint'], 'https://gateway.example')
        self.assertIsNone(call['effort'])
        self.assertEqual(call['retries'], '2')
        # The first step: the turn's own rows verbatim but its thinking, then the context switch.
        self.assertEqual(call['first'], 'First task')
        self.assertEqual(call['kinds'], ['user', 'assistant', 'assistant', 'user', 'assistant', 'user', 'assistant'])
        self.assertFalse(call['thinking'])
        self.assertIn('Current frontier (3 entries):\n\n  [0] asst_text | "I will look"\n'
                      '  [1] tool_exchange | "Bash(ls) -> a.txt b.txt"\n  [2] asst_text | "done"', call['instruction'])
        self.assertNotIn('thinking', call['instruction'])
        # Nothing of the call stays to outlive the agent: no file of its run, nor Claude's project folder for it.
        runs = Path(os.environ['HOME']) / '.multiverse' / 'runs' / 'compaction'
        self.assertEqual([path for path in runs.rglob('*') if not path.is_dir()], [])
        self.assertEqual([d.name for d in (self.config / 'projects').iterdir() if 'runs-compaction' in d.name], [])
        later = [Node(0, turn.leaves[:2], 'I looked.', 3), *turn.leaves[2:]]
        source.merge(turn, later, builder)
        call = self.calls()[-1]
        # Later steps: the prompt, one assistant row per frontier entry (thinking verbatim), the context switch.
        self.assertEqual(call['kinds'], ['user', 'assistant', 'assistant', 'user', 'assistant'])
        self.assertEqual(call['assistant'][:2], ['**Compacted summary (2 entries):**\n\nI looked.', 'done'])
        self.assertFalse(call['thinking'])
        self.assertIn('[0] summary node (covers 2 leaves) | "I looked."\n  [1] asst_text | "done"', call['instruction'])

class AdapterTest(Fixture):
    def values(self):
        return dict(name='worker', agent_id=self.agent_dir.name, session_id=self.session_id, bootstrap='Hi',
                    bootstrap_json='"Hi"', task='', agent_dir=str(self.agent_dir), harness_dir='', session_file='',
                    bootstrap_file='', task_file='', workspace=str(self.work), model='',
                    control_socket=str(self.work / 'inbox.sock'))

    def settings(self, command):
        return json.loads(command.argv[command.argv.index('--settings') + 1])

    def session(self):
        return SessionHandle(self.agent_dir.name, 'claude', str(self.work), native_id=self.session_id,
                             session_file=str(self.agent_dir / 'session.jsonl'))

    def refused(self, mode='spawn'):
        """Why mv2 refuses to start the agent; fails when it starts."""
        context = LaunchContext(mode, self.values())
        with self.assertRaises(LaunchRefused) as caught:
            self.adapter.spawn(context) if mode == 'spawn' else self.adapter.resume(self.session(), context)
        self.assertIn('compaction', str(caught.exception))
        return str(caught.exception)

    def test_codex_threshold_leaves_claude_on_its_own_compaction_hook(self):
        """Enabling a Codex threshold in the same universe must never give Claude a turn-end trigger."""
        def launch(**others):
            configure(self.root, {'harnesses': {'claude': {'enabled': True}, **others}})
            command = self.adapter.spawn(LaunchContext('spawn', self.values()))
            self.assertNotIn('history', command.plugins)
            self.assertNotIn('history_policy', command.plugins)
            self.assertEqual(command.environment['MV2_COMPACTION'], '1')
            return self.settings(command)['hooks']['PreCompact'], command.plugins['plugins']['compaction']['added']

        expected = launch()
        for options in ({}, {'trigger_percent': 75}):
            with self.subTest(options=options):
                codex = {'enabled': True, 'builder': {'model': 'gpt-6.1-terra'}, **options}
                self.assertEqual(launch(codex=codex), expected)

    def test_a_launch_carries_compaction_only_while_it_is_on_and_otherwise_clears_its_old_item(self):
        """On, a launch carries the guard, MV2_COMPACTION and the plugin's Claude directory; off for this launch
        (opted out) none of them; off or not converted, no stale status item an earlier launch left (63cb144)."""
        item = self.agent_dir / 'status-items' / 'compaction.txt'

        def launch():
            item.parent.mkdir(parents=True, exist_ok=True)
            item.write_text('trees 51/52 · building\n')
            return self.adapter.spawn(LaunchContext('spawn', self.values()))
        unswitched(self.root)  # not set up yet
        off = launch()
        self.assertNotIn('hooks', self.settings(off))
        self.assertNotIn('MV2_COMPACTION', off.environment)
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        on = launch()
        hooks = self.settings(on)['hooks']['PreCompact'][0]['hooks'][0]
        self.assertIn('-m multiverse.plugins run compaction guard', hooks['command'])
        self.assertEqual(on.environment['MV2_COMPACTION'], '1')
        self.assertEqual(self.settings(on)['crossSessionInbound'], 'accept')
        # The bundled compaction plugin contributes it; compaction.json alone turns the plugin on.
        self.assertEqual(on.plugins['plugins']['compaction']['state'], 'loaded')
        self.assertEqual(on.plugins['plugins']['compaction']['added'], ['claude_plugin_dirs', 'claude_settings', 'environment'])
        # Its own Claude directory answers /compact (the mod has no copy of the hooks any more, so no switch tells it apart).
        directories = [on.argv[i + 1] for i, value in enumerate(on.argv) if value == '--plugin-dir']
        self.assertIn((PLUGIN / 'claude').resolve(), [Path(directory).resolve() for directory in directories])
        self.assertNotIn('MV2_COMPACTION_PLUGIN', on.environment)
        # Its status-line item, which the mod reads from status-items/compaction.txt.
        self.assertIn({'name': 'compaction', 'plugin': 'compaction', 'claude': True, 'tmux': False}, on.plugins['status_items'])
        self.assertTrue(item.exists())  # on: the hooks rewrite it
        # Off for this launch: its hooks stop early without MV2_COMPACTION, so nothing else would rewrite the old line.
        configure(self.root, {'enabled': True, 'harnesses': {'claude': {'enabled': False}}})
        opted_out = launch()
        self.assertNotIn('hooks', self.settings(opted_out))
        self.assertNotIn('MV2_COMPACTION', opted_out.environment)
        self.assertFalse(item.exists())
        (self.root / 'plugin-settings' / 'compaction.json').unlink()
        write(self.root / 'compaction.json', {'harnesses': {'claude': {'enabled': True}}})  # not converted yet
        with self.assertRaises(LaunchRefused):  # nothing starts, and the old line goes
            launch()
        self.assertFalse(item.exists())

    def test_a_broken_compaction_counts_only_for_supported_harnesses(self):
        """mv2 trusts the harnesses a manifest names only from its plugin API 1.23: declaring an older one passes every
        other test, and a compaction that fails to load then keeps Pi and Antigravity agents from starting too."""
        from multiverse.plugins import manifest
        mine = manifest.load(PLUGIN)
        self.assertEqual([family for family in manifest.FAMILIES if mine.launches(family)], ['claude', 'codex'])

    def test_settings_that_cannot_be_read_or_are_unconverted_never_start_an_agent(self):
        """With a file GOAT can't use, or a compaction.json not converted yet, an agent that started would run without
        compaction, and Claude's own would summarize it unnoticed: the launch is refused, the refusal and mv2 doctor
        say why, and turned off in plugins.json the agent starts."""
        from multiverse.plugins import config as plugins_config
        from multiverse.tools import doctor
        cases = [({'builder': {'model': 'sonnet'}}, 'belong to one harness'),
                 # written by hand (mv2 plugins settings --set): a GOAT before 469dd94 refuses the neutral name
                 ({'harnesses': {'claude': {'enabled': True, 'builder': {'transport_retries': 4}}}},
                  'transport_retries: this harness stores it as claude_max_retries'),
                 (None, 'compaction.json has not been converted: run mv2 plugins migrate')]
        for value, detail in cases:
            with self.subTest(detail=detail):
                if value is None:  # never the defaults in place of a compaction.json mv2 has not converted yet
                    (self.root / 'plugin-settings' / 'compaction.json').unlink()
                    write(self.root / 'compaction.json', {'harnesses': {'claude': {'enabled': True}}})
                    plugins_config.set_enabled(self.root, 'compaction', True)
                else:
                    configure(self.root, value)
                for mode in ('spawn', 'resume'):
                    self.assertIn(detail, self.refused(mode))
                self.assertTrue(any(problem.startswith('Plugin compaction: ') and detail in problem
                                    for problem in doctor.run(self.root)['problems']))
                if value is None:  # mv2 itself answers for a plugin whose settings it can't use
                    capability = compaction_capability(self.session())
                    self.assertEqual(capability.state, 'error')
                    self.assertIn(f"{detail}; agents won't start", capability.reason)
                plugins_config.set_enabled(self.root, 'compaction', False)  # the way out the refusal names
                self.assertNotIn('MV2_COMPACTION', self.adapter.spawn(LaunchContext('spawn', self.values())).environment)

    def test_an_unknown_setting_keeps_compaction_on_and_is_named_but_set_adds_none(self):
        """The user's rule: a key GOAT doesn't know (a newer GOAT's, or a typo) never turns compaction off, so a downgrade
        keeps working, but mv2 doctor and the settings screen name it; `mv2 plugins settings --set` of a key not there
        yet is a typo at the moment of typing, refused with nothing written."""
        from multiverse import plugins
        from multiverse.tools import doctor
        command = compaction('command')
        configure(self.root, {'colour': 'red', 'harnesses': {'claude': {'enabled': True, 'builder': {'colur': 'x'}}}})
        file = self.root / 'plugin-settings' / 'compaction.json'
        self.assertIn('MV2_COMPACTION', self.adapter.spawn(LaunchContext('spawn', self.values())).environment)
        named = [f'{file}: unknown setting {key}: ignored' for key in ('colour', 'harnesses.claude.builder.colur')]
        problems = doctor.run(self.root)['problems']
        for line in named:  # once each: mv2 lists the settings check's notes, so GOAT's doctor check doesn't repeat them
            self.assertEqual(sum(problem.startswith('Plugin compaction: ') and line in problem for problem in problems),
                             1, line)
        self.assertEqual([line.split(': ignored')[0] for line in command.overview(self.root)['unknown']],
                         [line.split(': ignored')[0] for line in named])  # the settings screen's warnings
        values, problem, _, notes = plugins.settings_of(self.root, 'compaction')  # mv2 plugins info and settings
        self.assertIsNone(problem)
        self.assertEqual([note.split(': ignored')[0] for note in notes],
                         ['unknown setting colour', 'unknown setting harnesses.claude.builder.colur'])
        before = file.read_bytes()
        with self.assertRaisesRegex(ValueError, 'compaction has no setting harnesses.claude.builder.efort'):
            plugins.edit_settings(self.root, 'compaction', {'harnesses.claude.builder.efort': 'low'})
        self.assertEqual(file.read_bytes(), before)
        plugins.edit_settings(self.root, 'compaction', {'harnesses.claude.builder.effort': 'low'})  # a known key: fine
        self.assertEqual(json.loads(file.read_text())['harnesses']['claude']['builder'], {'colur': 'x', 'effort': 'low'})
        # A known key with a bad value still stops the agent (the table above has more), and --set can still fix it while
        # the file holds an unknown key: that key is judged by the file's keys as written, not refused as new.
        configure(self.root, {'harnesses': {'claude': {'enabled': True, 'builder': {'colur': 'x', 'concurrency': 0}}}})
        self.assertIn('concurrency', self.refused())
        plugins.edit_settings(self.root, 'compaction', {'harnesses.claude.builder.concurrency': 1})
        self.assertIn('MV2_COMPACTION', self.adapter.spawn(LaunchContext('spawn', self.values())).environment)

    def test_a_model_the_harness_stops_allowing_keeps_compaction_on_and_failing_never_claudes(self):
        """Seen live (2026-11-13): harness.json's models stopped allowing GOAT's fallback model, the settings check
        refused the whole file, and three agents' automatic compactions went to Claude's own. A fallback the harness
        won't run is only noted; a model it won't run keeps compaction on, so each compaction fails with the reason
        and the guard refuses Claude's, launches included."""
        from multiverse import plugins
        from multiverse.tools import doctor
        support = compaction('support')
        harness_json = self.root / 'harnesses/claude/harness.json'
        value = read(harness_json)
        file = self.root / 'plugin-settings' / 'compaction.json'
        # What the default builder `sonnet` is comes from mv2's table, which follows Claude Code (5.6 since 2.1.354).
        sonnet = support.MV.universe(self.root).harness('claude').check('sonnet').model
        value['settings']['models'] = {sonnet: {}, 'claude-haiku-5-5': {}}
        write(harness_json, value)
        # GOAT's default fallback, Sonnet 4.6, also where the file says null as GOAT's defaults file writes it (the user,
        # 2026-12-06): a universe whose models leave it out gets no note, so a fresh one like Silicon23's starts with
        # mv2 doctor clean, and a refused turn says how to allow it. false means none.
        for written, fallback in (({}, 'claude-sonnet-4-6'), ({'fallback_model': None}, 'claude-sonnet-4-6'),
                                  ({'fallback_model': False}, None)):
            with self.subTest(written=written):
                configure(self.root, {'harnesses': {'claude': {'enabled': True, 'builder': written}}})
                self.assertEqual(plugins.settings_of(self.root, 'compaction')[3], ())
                opened = support.open_agent(self.root, self.agent_dir.name)
                self.assertEqual(opened.settings.builder.fallback_model, fallback)
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        opened = support.open_agent(self.root, self.agent_dir.name)
        self.assertEqual(opened.source.fallback_problem(opened.settings.builder), "the backup model claude-sonnet-4-6 "
                         "isn't allowed here. Add it to the models in harnesses/claude/harness.json")
        # A fallback named but not allowed: on, building with the model; the settings' notes say the fallback isn't used.
        configure(self.root, {'harnesses': {'claude': {'enabled': True,
                                                       'builder': {'fallback_model': 'claude-sonnet-4-6'}}}})
        self.assertIsNone(support.state(self.root, 'claude', 'claude')[1])
        _, problem, _, notes = plugins.settings_of(self.root, 'compaction')
        self.assertIsNone(problem)
        self.assertTrue(any("fallback_model 'claude-sonnet-4-6' is not used" in note for note in notes), notes)
        # A build asks the same before a refused turn switches, so it never runs a model the harness won't run, nor
        # the model itself again (`sonnet` is the model allowed above).
        opened = support.open_agent(self.root, self.agent_dir.name)
        self.assertIn('claude-sonnet-4-6', opened.source.fallback_problem(opened.settings.builder) or '')
        allowed = dataclasses.replace(opened.settings.builder, fallback_model='claude-haiku-5-5')
        self.assertIsNone(opened.source.fallback_problem(allowed))
        same = dataclasses.replace(opened.settings.builder, fallback_model=sonnet)
        self.assertEqual(opened.source.fallback_problem(same), f'the backup model {sonnet} is the same model as sonnet here')
        # One the models leave out is "not allowed", also one that takes no effort (qa-compaction: claude-haiku-4-5 was
        # noted as taking no effort, which hid what to fix).
        configure(self.root, {'harnesses': {'claude': {'enabled': True, 'builder': {'fallback_model': 'claude-haiku-4-5'}}}})
        notes = plugins.settings_of(self.root, 'compaction')[3]
        self.assertTrue(any("fallback_model 'claude-haiku-4-5' is not used" in note and 'not allowed' in note
                            for note in notes), notes)
        configure(self.root, {'harnesses': {'claude': {'enabled': True,
                                                       'builder': {'fallback_model': 'claude-sonnet-4-6'}}}})
        command = self.adapter.spawn(LaunchContext('spawn', self.values()))
        self.assertIn('MV2_COMPACTION', command.environment)
        self.assertNotIn('problem', command.plugins['plugins']['compaction'])
        # The model itself not allowed: no agent starts (the user, 2026-12-02), and the refusal says why.
        value['settings']['models'] = {'claude-haiku-5-5': {}}
        write(harness_json, value)
        _, problem, _, notes = plugins.settings_of(self.root, 'compaction')
        self.assertIsNone(problem)
        # mv2 plugins info, settings and the Plugins screen show it (qa-compaction): what happens, then mv2's reason,
        # its paths written from the universe so the cut at 200 characters keeps them.
        self.assertTrue(any(note.startswith("harnesses.claude.builder: agents won't start and compactions fail: ")
                            and 'harnesses/claude/harness.json' in note and str(self.root) not in note
                            for note in notes), notes)
        for mode in ('spawn', 'resume'):
            refused = self.refused(mode)
            self.assertIn('Compaction fails until this is fixed: ', refused)
            self.assertIn('not allowed', refused)
        self.assertIn("agents won't start", compaction_capability(self.session()).reason)
        self.assertEqual(sum(problem.startswith('Plugin compaction: ') and 'not allowed' in problem
                             for problem in doctor.run(self.root)['problems']), 1)  # once: GOAT's check doesn't repeat it
        # In an agent already running, a compaction fails with the reason, and the guard refuses Claude's.
        events = []
        self.assertEqual(entry.install(str(self.agent_dir), {'trigger': 'auto'}, events.append), 1)
        self.assertEqual([event['event'] for event in events if event['event'] in ('failed', 'unavailable')], ['failed'])
        self.assertIn('not allowed', events[-1]['message'])
        with patch.dict(os.environ, {'MV2_AGENT_DIR': str(self.agent_dir)}), patch('sys.stderr', new=io.StringIO()):
            self.assertEqual(entry.guard(json.dumps({'trigger': 'auto'})), 2)
        # The status line says "/compact failed" at once and keeps it (qa-compaction): a turn end and the hook's status
        # print the reason, where exit 1 with nothing printed reads to the hook as the plugin being off, dropping it.
        item = self.agent_dir / 'status-items' / 'compaction.txt'
        self.assertIn('/compact failed', item.read_text())
        for action in ('background', 'status'):
            with self.subTest(action=action), patch('sys.stdout', new=io.StringIO()) as out:
                self.assertEqual(entry.main([action, '--agent-dir', str(self.agent_dir)]), 0)
                printed = json.loads(out.getvalue().strip().splitlines()[-1])
                self.assertEqual((printed['event'], printed['enabled']), ('status', True))
                self.assertIn('not allowed', printed['problem'])
                self.assertIn('/compact failed', item.read_text())
        shown = compaction('command').run(self.root, agent='worker')  # mv2 compaction AGENT says why, exit 1
        self.assertEqual(shown['ok'], False)
        self.assertIn('not allowed', shown['problem'])
        # Turning compaction off for the harness stays the way out (the reviewer's probe): Claude compacts, its model
        # never checked; a check of it first would keep refusing an explicit off choice.
        plugins.edit_settings(self.root, 'compaction', {'harnesses.claude.enabled': False})
        events = []
        self.assertEqual(entry.install(str(self.agent_dir), {'trigger': 'auto'}, events.append), 0)
        self.assertEqual([event['event'] for event in events], ['unavailable'], events)
        with patch.dict(os.environ, {'MV2_AGENT_DIR': str(self.agent_dir)}), patch('sys.stderr', new=io.StringIO()):
            self.assertEqual(entry.guard(json.dumps({'trigger': 'auto'})), 0)
        # Off for the harness, nothing names its model: the agent starts, no note, and mv2 doctor is quiet about it.
        self.assertNotIn('MV2_COMPACTION', self.adapter.spawn(LaunchContext('spawn', self.values())).environment)
        self.assertEqual(plugins.settings_of(self.root, 'compaction')[3], ())
        self.assertFalse(any(problem.startswith('Plugin compaction: ') for problem in doctor.run(self.root)['problems']))
        plugins.edit_settings(self.root, 'compaction', {'harnesses.claude.enabled': True})
        # --set can change other settings, never write a model the harness won't run, and can fix this one.
        before = file.read_bytes()
        with self.assertRaisesRegex(ValueError, 'not allowed'):
            plugins.edit_settings(self.root, 'compaction', {'harnesses.claude.builder.model': 'claude-opus-5-5'})
        self.assertEqual(file.read_bytes(), before)
        plugins.edit_settings(self.root, 'compaction', {'harnesses.claude.default.budget': 50000})
        plugins.edit_settings(self.root, 'compaction', {'harnesses.claude.builder.model': 'claude-haiku-5-5'})
        self.assertIsNone(support.state(self.root, 'claude', 'claude')[1])

    def test_the_default_builder_builds_on_every_claude_provider_without_an_effort_where_the_model_takes_none(self):
        """Where a provider's `sonnet` is a model that takes no effort (claude-sonnet-4-5 on Bedrock), checking it at the
        default effort turned GOAT off there (Claude compacted alone) and the run refused the pair. Such a model builds
        without an effort, one that takes efforts keeps its own, and what Claude can't take there still turns GOAT off.
        Which model a provider serves changes with Claude Code, so what each row expects comes from mv2's table."""
        from contextlib import contextmanager
        from dataclasses import replace
        support, providers = compaction('support'), ('CLAUDE_CODE_USE_BEDROCK', 'CLAUDE_CODE_USE_VERTEX',
                                                     'CLAUDE_CODE_USE_FOUNDRY')
        r, _ = conversation()
        self.write_transcript(r.rows[:12])
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})

        @contextmanager
        def routed(variable):
            """os.environ routed to one provider's variable (None: the Anthropic API), the others cleared."""
            with patch.dict(os.environ, {variable: '1'} if variable else {}):
                for other in set(providers) - {variable}:
                    os.environ.pop(other, None)
                yield

        def efforts(variable, model):
            """The efforts mv2's table lists for what `model` is on that provider."""
            with routed(variable):
                harness = support.MV.universe(self.root).harness('claude')
                found = harness.check(model)
                self.assertTrue(found.ok, found.reason)
                return next(entry.efforts for entry in harness.models().models if entry.id == found.model)

        # A model that takes no effort on a provider, and one (from its alias) on the Anthropic API: today `sonnet` on
        # Bedrock. Without one anywhere the table has no such case left, and this test needs another.
        bare = next(((variable, alias) for alias in ('sonnet', 'haiku', 'opus') for variable in providers
                     if not efforts(variable, alias) and 'low' in efforts(None, alias)), None)
        self.assertIsNotNone(bare, "mv2's table has no alias that takes no effort on Bedrock, Vertex or Foundry")
        on = [(variable, 'sonnet') for variable in (None, *providers)]  # the default builder everywhere
        on += [('CLAUDE_CODE_USE_BEDROCK', 'claude-sonnet-4-6'), bare]  # a fallback that takes efforts; one that doesn't
        for variable, model in dict.fromkeys(on):
            effort = 'medium' if efforts(variable, model) else None
            with self.subTest(provider=variable, model=model, effort=effort), routed(variable):
                settings, problem = support.state(self.root, 'claude', 'claude')
                self.assertIsNone(problem)
                self.assertIn('MV2_COMPACTION', self.adapter.spawn(LaunchContext('spawn', self.values())).environment)
                source = self.source()
                turn = source.turns()[0]
                source.merge(turn, list(turn.leaves), replace(settings.builder, model=model))
                argv = self.calls()[-1]['argv']
                log = source.store.directory / 'build.log'
                noted = log.exists() and 'takes no effort, so its merges run without one' in log.read_text()
                if effort is None:
                    self.assertNotIn('--effort', argv)
                    self.assertTrue(noted)  # whoever set an effort sees why it isn't used
                else:
                    self.assertEqual(argv[argv.index('--effort') + 1], effort)
                if log.exists():
                    log.unlink()
        # Decided for every run: each run reads the harness's routing again, so a "no effort" kept from one provider
        # would replace the configured effort with the model's default once the routing is gone.
        harness_json = self.root / 'harnesses/claude/harness.json'
        value = read(harness_json)
        source = self.source()
        turn = source.turns()[0]
        builder = config.Builder(model=bare[1], effort='low')
        for routing, expected in (({bare[0]: '1'}, None), ({}, 'low')):
            with self.subTest(routing=routing):
                value['settings']['env'] = routing
                write(harness_json, value)
                source.merge(turn, list(turn.leaves), builder)
                argv = self.calls()[-1]['argv']
                self.assertEqual(argv[argv.index('--effort') + 1] if '--effort' in argv else None, expected)
        # "Takes none" is the catalog's word: a model that takes efforts but has no default also checks with effort
        # None, and must keep refusing an effort it doesn't offer instead of dropping it silently.
        from multiverse.plugins import api
        effort_for, NotTaken = compaction('sources.claude').effort_for, compaction('sources.claude').NotTaken

        class Harness:
            def __init__(self, efforts):
                self.efforts = efforts

            def check(self, model, effort=None):
                taken = effort is None or effort in self.efforts
                return api.ModelCheck(ok=taken, model='m', effort=None, verified=True,
                                      reason=None if taken else f'm does not take effort {effort}')

            def models(self):
                return api.ModelCatalog(models=(api.Model(id='m', name='m', efforts=self.efforts),), free_form=False,
                                        source='table')
        self.assertIsNone(effort_for(Harness(()), 'm', 'medium'))
        with self.assertRaises(NotTaken):
            effort_for(Harness(('low', 'high')), 'm', 'medium')
        with patch.dict(os.environ, {'CLAUDE_CODE_USE_BEDROCK': '1'}):
            configure(self.root, {'harnesses': {'claude': {'enabled': True, 'builder': {'model': 'claude-mythos-5'}}}})
            self.assertIn("model 'claude-mythos-5': claude-mythos-5 isn't offered on",
                          support.state(self.root, 'claude', 'claude')[1] or '')
        # An effort the fallback doesn't offer only notes that the fallback isn't used, where the model takes none.
        with routed(bare[0]):
            configure(self.root, {'harnesses': {'claude': {'enabled': True, 'builder': {
                'model': bare[1], 'effort': 'extreme', 'fallback_model': 'claude-sonnet-4-6'}}}})
            notes = []
            self.assertIsNone(support.state(self.root, 'claude', 'claude', notes=notes)[1])
            self.assertIn("fallback_model 'claude-sonnet-4-6' is not used", ' '.join(notes))
            self.assertIn('claude-sonnet-4-6 does not take effort extreme', ' '.join(notes))

    def test_the_compaction_capability_says_whether_this_session_compacts(self):
        """Judged by the launch's own plugins entry (6bf44a3, b5d2d89) and by the bridge it needs; "supported" for a
        session without tree compaction is believed."""
        from dataclasses import replace
        session = self.session()
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        self.assertEqual(compaction_capability(session).state, 'supported')
        self.assertIsNone(self.source().unavailable())
        # A launch with no plugins record is from before compaction became a plugin: no tree compaction until it restarts.
        for native_mode in (None, {'fallback_reason': 'Launched without compaction: x'}):
            capability = compaction_capability(replace(session, state='running', native_mode=native_mode))
            self.assertEqual(capability.state, 'error')
            self.assertEqual(capability.reason, 'this session was launched before compaction became a plugin; '
                                                'restart the agent to use compaction')
        # A running launch is judged by compaction's own entry in its plugins record: its fallback note can hold
        # another plugin's problem or the harness's own note (a resume started fresh).
        loaded = {'plugins': {'plugins': {'compaction': {'state': 'loaded',
                                                         'added': ['claude_plugin_dirs', 'claude_settings', 'environment']}}}}
        for note in ('No saved Claude conversation for this session; started it fresh under the same session ID',
                     'plugin notes was left out: its settings cannot be used: x'):
            noted = replace(session, state='running', native_mode={'fallback_reason': note})
            self.assertEqual(compaction_capability(noted, loaded).state, 'supported')
        without = {'plugins': {'plugins': {'compaction': {'state': 'loaded', 'added': ['claude_plugin_dirs'],
                                                          'problem': 'Launched without compaction: not converted'}}}}
        capability = compaction_capability(replace(session, state='running'), without)
        self.assertEqual(capability.state, 'error')
        self.assertIn('Launched without compaction: not converted; restart', capability.reason)
        capability = compaction_capability(replace(session, state='running'), {'plugins': {'plugins': {}}})
        self.assertIn('was not on when this session launched', capability.reason)
        configure(self.root, {'harnesses': {'claude': {'enabled': False}}})
        self.assertEqual(compaction_capability(session).state, 'unavailable')
        write(self.root / 'harnesses/claude/harness.json', {'schema': 2, 'adapter': 'claude', 'settings': {'inbox_bridge': False}})
        capability = compaction_capability(session)
        self.assertEqual(capability.state, 'unavailable')
        self.assertIn('inbox_bridge', capability.reason)
        self.assertIn('inbox_bridge', self.source().unavailable())

    def test_only_a_deliberate_refusal_of_the_guard_blocks_claudes_compaction(self):
        """b5d2d89: the launch's PreCompact command blocks Claude's compaction only on the guard's exit 2, which really
        comes through mv2's helper runner; a missing, off or broken plugin (exit 1) must let Claude compact, and a
        broken runner would quietly stop guarding."""
        import subprocess
        import multiverse
        from multiverse.plugins import config as plugins_config
        guard = compaction('plugin').GUARD
        fake = self.work / 'fake-python'
        fake.write_text('#!/bin/sh\nexit "$FAKE_EXIT"\n')
        fake.chmod(0o755)
        for code, expected in ((0, 0), (1, 0), (2, 2), (3, 0)):
            with self.subTest(code=code):
                result = subprocess.run(['sh', '-c', guard], input='{}', capture_output=True, text=True,
                                        env={**os.environ, 'MV2_PYTHON': str(fake), 'FAKE_EXIT': str(code)})
                self.assertEqual(result.returncode, expected)
        # The PYTHONPATH the guard's child gets: MV2_SOURCE first, unless it is already the first entry (the multiverse
        # mod's rule, so the two never disagree or stack it twice); later or as a mere prefix it still goes first.
        seen = self.work / 'seen-path'
        echo = self.work / 'echo-python'
        echo.write_text(f'#!/bin/sh\nprintf %s "$PYTHONPATH" > "{seen}"\n')
        echo.chmod(0o755)
        environment = {key: value for key, value in os.environ.items() if key not in ('PYTHONPATH', 'MV2_SOURCE')}
        for source, path, expected in (('/s', None, '/s'), ('/s', '/user', '/s:/user'), ('/s', '/s', '/s'),
                                       ('/s', '/s:/user', '/s:/user'), ('/s', '/user:/s', '/s:/user:/s'),
                                       ('/s', '/s2', '/s:/s2'), (None, '/user', '/user')):
            with self.subTest(source=source, path=path):
                extra = {key: value for key, value in (('MV2_SOURCE', source), ('PYTHONPATH', path)) if value}
                subprocess.run(['sh', '-c', guard], input='{}', capture_output=True, text=True,
                               env={**environment, **extra, 'MV2_PYTHON': str(echo)})
                self.assertEqual(seen.read_text(), expected)
        # The whole chain: mv2's helper runner, then this plugin's guard, which refuses (no tree compaction installed).
        plugins_config.set_enabled(self.root, 'compaction', True)
        source = str(Path(multiverse.__file__).resolve().parents[1])
        result = subprocess.run(['sh', '-c', guard], input='{}', text=True, capture_output=True,
                                env={**environment, **plugin_path(), 'PYTHONPATH': source, 'MV2_PYTHON': sys.executable,
                                     'MV2_UNIVERSE': str(self.root)})  # not an agent runner's own MV2_SOURCE: it goes first
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn('blocked', result.stderr)  # the guard's refusal, not a usage error's exit 2
        # MV2_SOURCE, not the interpreter's own mv2: a run copy, worktree or non-editable install can hold another
        # multiverse; imported from there the guard exits 1 and Claude's own compaction slips through.
        stub = self.work / 'other-mv2' / 'multiverse' / 'plugins'
        stub.mkdir(parents=True)
        (stub.parent / '__init__.py').write_text('')
        (stub / '__init__.py').write_text('')
        (stub / '__main__.py').write_text('raise SystemExit(1)\n')
        other = self.work / 'other-python'
        other.write_text(f'#!/bin/sh\nPYTHONPATH="${{PYTHONPATH:+$PYTHONPATH:}}{stub.parent.parent}" exec "{sys.executable}" "$@"\n')
        other.chmod(0o755)
        environment = {key: value for key, value in os.environ.items() if key != 'PYTHONPATH'}
        result = subprocess.run(['sh', '-c', guard], input='{}', text=True, capture_output=True,
                                env={**environment, **plugin_path(), 'MV2_SOURCE': source, 'MV2_PYTHON': str(other),
                                     'MV2_UNIVERSE': str(self.root)})
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn('blocked', result.stderr)

    def test_the_claude_directorys_hidden_manifest_is_packaged(self):
        """A pip-installed copy without its hidden .claude-plugin/plugin.json has no Claude directory, so nothing
        answers /compact while the launch still guards Claude's own; `**` does not reach hidden directories."""
        import tomllib
        from pathlib import PurePosixPath
        pyproject = tomllib.loads((PLUGIN / 'pyproject.toml').read_text())
        patterns = pyproject['tool']['setuptools']['package-data']['mv2_compaction']
        manifest = PurePosixPath('claude/.claude-plugin/plugin.json')
        self.assertTrue((PLUGIN / manifest).is_file())
        self.assertTrue(any(manifest.match(pattern) for pattern in patterns if '**' not in pattern))

    def test_converting_compaction_json_keeps_every_harness_and_setting_as_the_old_file_resolved_them(self):
        """b5d2d89: converting (mv2 plugins migrate) never turns a harness on or off or changes a setting; claude-opus
        once turned on and spent tokens on background trees."""
        from multiverse import plugins
        from multiverse.plugins import settings as plugin_settings
        BUILDER_DEFAULTS = compaction('sources.claude').BUILDER_DEFAULTS
        old = {'schema': 1, 'enabled': False, 'default': {'scheduler': 'last_k_raw', 'k': 2, 'budget': 0},
               'harnesses': {'claude': {'enabled': True, 'default': {'budget': 200000}, 'builder': {'effort': 'high'}}}}
        unswitched(self.root)  # a universe from before the switch
        write(self.root / 'compaction.json', old)
        before = config.parse(old).for_harness('claude', BUILDER_DEFAULTS)  # what the old file meant
        planned = [item for item in plugins.migrations(self.root) if item['plugin'] == 'compaction']
        self.assertEqual([(item['kind'], 'problem' in item) for item in planned], [('legacy', False)])
        done = plugins.migrate(self.root, planned[0])
        self.assertIs(done['on'], True)
        self.assertFalse((self.root / 'compaction.json').exists())
        self.assertTrue(Path(done['backup']).is_file())
        written = read(self.root / 'plugin-settings' / 'compaction.json')
        self.assertEqual(written, {'schema': 2, 'default': old['default'],  # every harness's switch written out
                                   'harnesses': {'claude': {'enabled': True, 'default': {'budget': 200000},
                                                            'builder': {'effort': 'high'}}}})
        self.assertIs(read(self.root / 'plugins.json')['enabled']['compaction'], True)
        self.assertEqual(config.load(self.root).for_harness('claude', BUILDER_DEFAULTS), before)  # nothing changed
        # Still on, now through plugins.json: the launch still gets the guard.
        on = self.adapter.spawn(LaunchContext('spawn', self.values()))
        self.assertEqual(on.environment['MV2_COMPACTION'], '1')
        # The plugin's own check refuses what schema 2 does not allow.
        from multiverse.plugins import loader
        found = plugins.entry(self.root, 'compaction')
        write(self.root / 'plugin-settings' / 'compaction.json', {'schema': 2, 'enabled': True})
        check = loader.load(found).registrations.settings_check
        self.assertIn('plugins.json', plugin_settings.read(self.root, found.manifest, check).problem)
        # Every harness exactly as each old file resolved it: with an old file of top-level off and claude on,
        # another Claude harness such as claude-opus must stay off.
        plugin = compaction('plugin')
        claude = json.loads((self.root / 'harnesses/claude/harness.json').read_text())
        write(self.root / 'harnesses/claude-opus/harness.json', claude)
        olds = [{'schema': 1, 'enabled': False, 'harnesses': {'claude': {'enabled': True}}},
                {'enabled': True},
                {'enabled': True, 'harnesses': {'claude-opus': {'enabled': False}}},
                {},
                {'schema': 1, 'enabled': False, 'default': {'budget': 5}},
                {'enabled': True, 'default': {'scheduler': 'proportional', 'budget': 900},
                 'harnesses': {'claude': {'default': {'budget': 10}, 'builder': {'effort': 'high', 'claude_max_retries': 5}},
                               'claude-opus': {'enabled': False, 'builder': {'model': 'opus'}}}},
                {'enabled': False, 'harnesses': {'gone': {'enabled': True}}}]
        for old in olds:
            with self.subTest(old=old), patch.dict(os.environ, {'MV2_UNIVERSE': str(self.root)}):
                new, on = plugin.migrate(old, 'legacy')
                before, after = config.parse(old), config.parse(new)
                for harness in ('claude', 'claude-opus', *before.harnesses):
                    was = before.for_harness(harness, BUILDER_DEFAULTS)
                    now = after.for_harness(harness, BUILDER_DEFAULTS)
                    self.assertEqual(was.enabled, on and now.enabled, harness)
                    self.assertEqual((was.default, was.builder), (now.default, now.builder), harness)


class DashboardDataTest(Fixture):
    def test_an_agent_of_a_harness_without_compaction_is_refused_plainly(self):
        """COMPACTION-6: an answer to the person, as mv2 gives for an unknown agent, never a plugin failure with an
        exception name and a traceback in errors.log."""
        import dataclasses
        command, support = compaction('command'), compaction('support')
        real = support.MV.harness_info
        other = lambda universe, harness, **rest: dataclasses.replace(real(universe, harness, **rest), family='sleeper')
        with patch.object(support.MV, 'harness_info', side_effect=other):
            with self.assertRaises(ValueError) as caught:
                command.run(self.root, agent=self.agent_dir.name)
        self.assertNotIsInstance(caught.exception, pipeline.CompactionError)
        self.assertIn('does not support compaction: tree compaction works only for Claude and Codex agents', str(caught.exception))

    @unittest.skipUnless(hasattr(__import__('multiverse.plugins.api', fromlist=['api']), 'AccessDenied'),
                         'a plugin that is off is denied its agents from plugin API 1.13')
    def test_compaction_can_be_set_up_where_it_is_off(self):
        """Where compaction is off it may not read agents (plugin API 1.13), yet its settings screen opens there to
        set it up first: a denial must never fail the screen or its save, nor read as a harness without compaction."""
        from multiverse.plugins import config as plugins_config
        command = compaction('command')
        plugins_config.set_enabled(self.root, 'compaction', False)
        view = command.overview(self.root)
        self.assertEqual([row['name'] for row in view['harnesses'] if row['supported']], ['claude', 'codex'])
        self.assertEqual((view['agents'], view['agents_note']), ([], command.OFF_HERE))  # this universe has one
        saved = command.save_settings(self.root, {'harnesses': {'claude': {'enabled': True, 'default': {'k': 3}}}})
        self.assertEqual(saved['agents_note'], command.OFF_HERE)
        self.assertEqual(read(self.root / 'plugin-settings' / 'compaction.json')['harnesses']['claude']['default'],
                         {'k': 3})

    def test_the_context_column_shows_compactions_estimate_only_until_a_real_response(self):
        """After an install, core's reading is the stale size from before the compaction (the stored rows carry no
        usage): the column must stand in for core's Context with the estimate and give way at the next real
        response, or the dashboard shows a plausible but wrong size."""
        from multiverse import plugins
        from multiverse.plugins import loader
        plugin = compaction('plugin')
        directory, install = self.agent_dir / 'compaction', str(uuid4())
        write(directory / 'installs' / f'{install}.json',
              {'stats': {'tokens_after': 22000}, 'install_id': install, 'created_at': '2026-10-04T00:10:00+00:00'})

        def row(responded='2026-10-04T00:05:00+00:00', window=200000, state='ok'):
            context = {'tokens': 150010, 'window': window, 'percent': 75, 'responded_at': responded}
            return {'id': self.agent_dir.name, 'universe': str(self.root),
                    'usage': {'state': state, 'value': {'context': context}}}
        self.assertIsNone(plugin.context_cell(row()))  # its install not recorded yet: core's own cell
        (directory / 'installed.jsonl').write_text(json.dumps({'install': install, 'rows': [], 'at': '2026-10-04T05:00:00+00:00'}) + '\n')
        for case, expected in ((row(), '~22k/200k'), (row(responded=None), '~22k/200k'), (row(window=None), '~22k'),
                               (row(state='unavailable'), '~22k'),
                               (row(responded='2026-10-04T00:11:00+00:00'), None)):  # a real response since
            with self.subTest(case=case['usage']):
                self.assertEqual(plugin.context_cell(case), expected)
                self.assertEqual(plugin.estimate_line(case) is None, expected is None)
        column = loader.load(plugins.entry(self.root, 'compaction')).registrations.columns['context']
        self.assertEqual((column.title, column.replaces, column.fallback), ('Context', 'context', 'context'))

    def test_the_settings_screens_read_and_save_through_the_command(self):
        """The screens' data: "trees N/M" as the status line counts it (b3d70dc), previews that never save, the whole
        file checked before writing, failures numbered as the plan numbers turns, an agent's own scheduler saved and
        dropped; each wrong one is believed on screen."""
        command, agent = compaction('command'), self.agent_dir.name
        r = Rows()
        for index in range(4):
            r.user(f'Task {index}', f'p{index}')
            r.assistant(f'm{index}', {'type': 'text', 'text': f'first answer {index}'}, 5)
            r.assistant(f'n{index}', {'type': 'text', 'text': f'second answer {index}'}, 5)
        self.write_transcript(r.rows)
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        view = command.overview(self.root)
        claude = next(row for row in view['harnesses'] if row['name'] == 'claude')
        self.assertEqual((claude['enabled'], claude['options'], claude['builder']['model'], claude['problem']),
                         (True, ['claude_max_retries'], 'sonnet', None))
        # Claude's settings keep claude_max_retries, which a GOAT before 469dd94 also reads (a downgrade keeps
        # compaction on); in effect it is the builder's transport_retries.
        self.assertEqual(claude['builder']['transport_retries'], 3)
        self.assertEqual(view['file'], {'schema': 2, 'harnesses': {'claude': {'enabled': True}}})
        row = next(row for row in view['agents'] if row['id'] == agent)
        # "trees N/M" as the status line says it; the agents table shows the last count learned, none yet.
        self.assertEqual((row['scheduler_from'], row['trees'], row['turns']), ('universe', None, None))
        shown = command.run(self.root, agent=agent)
        self.assertEqual((shown['trees'], shown['turns']), (0, 3))  # every turn but the newest has ended; no trees
        self.assertNotIn('trees_cached', shown)
        row = next(row for row in command.overview(self.root)['agents'] if row['id'] == agent)
        self.assertEqual((row['trees'], row['turns']), (0, 3))
        self.assertEqual((self.agent_dir / 'status-items' / 'compaction.txt').read_text(), 'trees 0/3\n')
        # The whole file and Claude's own checks run before anything is written.
        with self.assertRaisesRegex(ValueError, 'effort'):
            command.save_settings(self.root, {'harnesses': {'claude': {'enabled': True, 'builder': {'effort': 'extreme'}}}})
        self.assertEqual(json.loads((self.root / 'plugin-settings' / 'compaction.json').read_text()),
                         {'schema': 2, 'harnesses': {'claude': {'enabled': True}}})
        saved = command.save_settings(self.root, {'default': {'scheduler': 'uniform', 'budget': 0},
                                                    'harnesses': {'claude': {'enabled': True}}})
        self.assertEqual(saved['default'], {'scheduler': 'uniform', 'budget': 0})
        # Previews never save; the default preview follows the universe.
        current = command.agent_view(self.root, agent=agent)
        self.assertEqual((current['scheduler_from'], current['summary']['turns'], current['summary']['summarized']),
                         ('universe', 4, 4))
        self.assertEqual((current['trees'], current['turns']), (0, 3))
        kept = command.agent_view(self.root, agent=agent, scheduler={'scheduler': 'last_k_raw', 'k': 4, 'budget': 0})
        self.assertEqual((kept['summary']['summarized'], kept['summary']['after_partial']), (0, False))
        self.assertEqual(kept['summary']['tokens_after'], kept['summary']['tokens_before'])
        self.assertTrue(command.agent_view(self.root, agent=agent, scheduler=None)['summary']['after_partial'])
        self.assertFalse(config.agent_file(self.agent_dir).exists())
        self.assertEqual(current['failures'], [])
        # A turn whose build is still failed says why, numbered as the plan numbers it.
        find_agent = compaction('command').find_agent
        turns = pipeline.conversation(find_agent(self.root, agent).source.turns())
        store = Store(self.agent_dir)
        store.set_failure(turns[2].id, 'the model refused this merge')
        store.set_failure('0123456789abcdef', 'gone')
        failing = command.agent_view(self.root, agent=agent)
        self.assertEqual(failing['failures'], ['turn 3: the model refused this merge', 'turn 01234567: gone'])
        self.assertEqual(command.agent_view(self.root, agent=agent, preview=False)['failures'], failing['failures'])
        store.set_failure(turns[2].id, None)
        store.set_failure('0123456789abcdef', None)
        with self.assertRaisesRegex(ValueError, 'scheduler'):
            command.agent_view(self.root, agent=agent, scheduler={'scheduler': 'nope'})
        own = command.set_scheduler(self.root, agent=agent, scheduler={'scheduler': 'last_k_raw', 'k': 1, 'budget': 0})
        self.assertEqual((own['scheduler_from'], own['scheduler']['k']), ('agent', 1))
        self.assertEqual(next(row for row in command.overview(self.root)['agents']
                              if row['id'] == agent)['scheduler_from'], 'agent')
        self.assertEqual(command.set_scheduler(self.root, agent=agent, scheduler=None)['scheduler_from'], 'universe')
        self.assertFalse(config.agent_file(self.agent_dir).exists())

    def test_compaction_reads_the_transcript_store_of_the_agents_own_launches(self):
        """A dashboard or the plugin host may run with another CLAUDE_CONFIG_DIR than the agent's launches: reading
        this process's store instead finds no transcript, or another account's, and nothing says why."""
        home = self.work / 'agent-claude'  # the Claude home the agent's launches use, not this process's
        properties = read(self.agent_dir / 'properties.json')
        write(self.agent_dir / 'properties.json', {**properties, 'native_session_home': str(home)})
        r = Rows()
        r.user('only in the agent home', 'p0')
        r.assistant('m0', {'type': 'text', 'text': 'ok'}, 5)
        path = home / 'projects' / '-w' / f'{self.session_id}.jsonl'
        path.parent.mkdir(parents=True)
        path.write_text(''.join(json.dumps(row) + '\n' for row in r.rows))
        agent = compaction('support').open_agent(self.root, self.agent_dir.name)
        self.assertEqual([turn.prompt.content['text'] for turn in agent.source.turns()], ['only in the agent home'])


class UpdateTest(Fixture):
    def test_mv2_updates_step_carries_summaries_over_once_and_never_waits(self):
        """mv2 update runs it with a deadline (API 1.28): an idle agent's summaries are carried over, a busy one is left
        for its next compaction, nothing starts past the deadline, and a failure is said once without stopping the
        update; every agent left is named. Waiting on a build would spend the update's time; a failure that stopped
        there would end it; a silent skip would leave an agent unconverted with nothing saying so."""
        from multiverse.plugins import api
        support, regroup = compaction('support'), compaction('engine.regroup')
        source_class = compaction('sources.claude').ClaudeCompaction
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        r, _ = conversation()
        self.write_transcript(r.rows)
        store = compaction('engine.store').Store(self.agent_dir)
        store.trees.mkdir(parents=True, exist_ok=True)  # GOAT has built something here
        later = lambda: time.monotonic() + 60
        with self.assertRaises(api.UpdateLater) as caught:  # past the deadline: nothing starts; a note, no failure
            support.updated(self.root, time.monotonic())
        self.assertEqual(str(caught.exception), "left worker (the update's time was up)")
        with patch.object(api, 'UpdateLater', None), self.assertRaises(RuntimeError) as caught:  # an mv2 before 1.29
            support.updated(self.root, time.monotonic())
        self.assertIn("left worker (the update's time was up); each is carried over", str(caught.exception))
        self.assertFalse(regroup.done(store))
        with store.install_lock(), self.assertRaises(api.UpdateLater) as caught:  # a compaction runs: not waited on
            support.updated(self.root, later())
        self.assertIn('left worker (it was being built or compacted)', str(caught.exception))
        self.assertFalse(regroup.done(store))
        with patch.object(regroup, 'convert', return_value=None), \
                self.assertRaises(api.UpdateLater) as caught:  # what convert says while another process converts it
            support.updated(self.root, later())
        self.assertIn('left worker (another process was carrying it over)', str(caught.exception))
        self.assertFalse(regroup.done(store))
        # Its next use converts it, and then tells mv2 the step's work is done here, so doctor stops naming it.
        with patch.object(support.MV, 'update_done', create=True) as done:
            self.source().turns()
        self.assertTrue(regroup.done(store))
        done.assert_called_once_with(self.root)
        (store.directory / 'regroup.json').unlink()  # undone, for the update step below
        with patch.object(source_class, 'turns', side_effect=OSError('no space left')):
            with self.assertRaises(RuntimeError) as caught:
                support.updated(self.root, later())
        self.assertIn('could not carry over the summaries of worker (', str(caught.exception))  # by name
        self.assertIn('no space left', (store.directory / 'build.log').read_text())
        # Idle: carried over, through the step mv2 update runs (mv2 plugins migrate --apply), so it is GOAT's. Also with
        # a builder model the harness doesn't allow yet, as in a Silicon23 universe before its refresh: that stops
        # launches, but carrying over uses no model, and skipping it would leave the update without saying so.
        harness_json = self.root / 'harnesses/claude/harness.json'
        value = read(harness_json)
        value['settings']['models'] = {'claude-haiku-5-5': {}}
        write(harness_json, value)
        configure(self.root, {'harnesses': {'claude': {'enabled': True, 'builder': {'model': 'claude-sonnet-5-5'}}}})
        with self.assertRaises(compaction('engine.config').Unusable):
            support.open_agent(self.root, self.agent_dir.name)  # what a launch or a compaction meets
        import contextlib, io
        from multiverse.tools import plugins as tool
        with contextlib.redirect_stderr(io.StringIO()):
            tool.run(self.root, plugin_action='migrate', apply=True, recursive=True)
        self.assertTrue(regroup.done(store))
        record = (store.directory / 'regroup.json').read_text()
        with contextlib.redirect_stderr(io.StringIO()):
            tool.run(self.root, plugin_action='migrate', apply=True, recursive=True)
        self.assertEqual((store.directory / 'regroup.json').read_text(), record)  # done once: never again
        # Opening an agent: a harness with no compaction source is nothing to do and stays quiet; any other refusal is
        # that agent's failure, named, and the agent after it still converts. Taking a refusal for "no source" (both
        # are ValueErrors) would skip an agent in silence; an error that ended the loop would leave the rest.
        broken, codex = (self.root / 'state/agents' / f'00000000-0000-4000-8000-00000000000{n}' for n in (1, 2))
        for directory, name, harness in ((broken, 'broken', 'claude'), (codex, 'coder', 'codex')):
            write(directory / 'properties.json', {'id': directory.name, 'name': name, 'harness': harness})
            (directory / 'compaction' / 'trees').mkdir(parents=True)
        real = support.MV.harness_info

        def info(root, harness, agent=None):
            if agent is not None and agent.id == broken.name:
                raise api.Error('harnesses/claude/harness.json is not valid JSON')
            return real(root, harness, agent=agent)
        (store.directory / 'regroup.json').unlink()  # undone, so the agent after the broken one has work again
        with patch.object(support.MV, 'harness_info', info), store.install_lock(), \
                self.assertRaises(RuntimeError) as caught:  # one failed and one left: a failure, naming both
            support.updated(self.root, later())
        self.assertIn('could not carry over the summaries of broken (', str(caught.exception))
        self.assertIn('left worker (it was being built or compacted)', str(caught.exception))
        with patch.object(support.MV, 'harness_info', info), self.assertRaises(RuntimeError) as caught:
            support.updated(self.root, later())
        self.assertIn('could not carry over the summaries of broken (', str(caught.exception))
        self.assertNotIn('coder', str(caught.exception))
        self.assertTrue(regroup.done(store))


class InstallTest(Fixture):
    def test_install_streams_the_compacted_conversation_for_the_hook(self):
        """End to end through Claude's source: the stream the hook reads (each message, then the result last), the
        payload the next read recognizes the install by, and no second build of cached trees."""
        configure(self.root, {'harnesses': {'claude': {
            'enabled': True, 'builder': {'rate_limit': {'wait_seconds': {'first': 0.01, 'max': 0.01}}}}}})
        r = Rows()
        for index in range(4):
            r.user(f'Task {index}', f'p{index}')
            for step in range(3):
                r.assistant(f'm{index}-{step}', {'type': 'text', 'text': f'step {step} of task {index}'}, 5)
        self.write_transcript(r.rows)
        offered = [{'handle': row['uuid'], 'role': row['type']} for row in r.rows]
        events = []
        code = entry.install(str(self.agent_dir), {'trigger': 'manual', 'offered': offered}, events.append)
        self.assertEqual(code, 0, events[-1])
        kinds = [event['event'] for event in events]
        self.assertEqual(kinds[-1], 'result')
        self.assertLess(kinds.index('progress'), kinds.index('message'))
        messages = [event['message'] for event in events if event['event'] == 'message']
        self.assertEqual(len(messages), events[-1]['count'])
        payload = json.loads(Path(events[-1]['path']).read_text())
        self.assertEqual(payload['install_id'], events[-1]['install_id'])
        self.assertIsNone(Store(self.agent_dir).status()['activity'])
        # Turns 0 and 1 become their prompt and one summary; turns 2 and 3 stay whole, all of it built.
        self.assertFalse(any('keep' in message for message in messages))
        self.assertEqual(len(messages), 2 * 2 + 2 * 4)
        summaries = [message['text'] for message in messages if message.get('role') == 'assistant']
        self.assertEqual(summaries, ['I handled two steps.'] * 2 + [f'step {step} of task {task}' for task in (2, 3)
                                                                     for step in range(3)])
        self.assertEqual(len(self.calls()), 4)  # two merges for each three-leaf turn
        self.assertEqual(Store(self.agent_dir).tree_count(), 2)
        events = []
        entry.install(str(self.agent_dir), {'trigger': 'manual', 'offered': offered}, events.append)
        self.assertEqual(len(self.calls()), 4)

    def test_nothing_an_install_delivered_is_read_back_as_new_input_over_repeated_compactions(self):
        """qa-compaction on Claude 2.1.332: an install delivers a kept /multiverse inbox run as its command and output
        text, which mv2 reads as a command; read back as a turn, it was installed again at every compaction, so the
        inbox read was delivered once more each time and the conversation grew."""
        from datetime import datetime
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        r = Rows()
        r.user('Task 0', 'p0')
        r.assistant('m0', {'type': 'text', 'text': 'did task 0'}, 5)
        command = ('<command-name>/multiverse</command-name>\n            <command-message>multiverse</command-message>\n'
                   '            <command-args></command-args>')
        read = '<local-command-stdout>multiverse: 1 unread inbox-only message (now marked read):\n• user: review Thursday</local-command-stdout>'
        r.add('system', subtype='local_command', content=command)  # as Claude 2.1.332 stores a typed /multiverse inbox
        r.add('system', subtype='local_command', content=read, commandRun={'command': 'multiverse', 'args': ''})
        r.user('Task 1', 'p1')
        r.assistant('m1', {'type': 'text', 'text': 'did task 1'}, 5)
        live = list(r.rows)
        delivered = []
        for round in range(3):
            self.write_transcript(r.rows)
            offered = [{'handle': row['uuid'], 'role': row['type']} for row in live if row['type'] in ('user', 'assistant')]
            events = []
            code = entry.install(str(self.agent_dir), {'trigger': 'manual', 'offered': offered}, events.append)
            self.assertEqual(code, 0, events[-1])
            messages = [event['message'] for event in events if event['event'] == 'message']
            delivered.append(' '.join(message.get('text', '') for message in messages))
            # Claude then stores the boundary, a row per delivered message, the typed /compact's own rows, all with
            # the install's promptId; the boundary comes after the payload the install saved.
            r.clock = max(r.clock, datetime.now(START.tzinfo))
            r.boundary()
            live = []
            for index, message in enumerate(messages):
                if message['role'] == 'user':
                    live.append(r.user(message['text'], f'c{round}', origin=None))
                else:
                    live.append(r.assistant(f'c{round}-{index}', {'type': 'text', 'text': message['text']}, 0))
            r.user('<local-command-caveat>Caveat</local-command-caveat>', f'c{round}', isMeta=True)
            r.user('<command-name>/compact</command-name>', f'c{round}')
            r.user('<local-command-stdout>Compacted</local-command-stdout>', f'c{round}')
            live.append(r.user(f'Task {round + 2}', f'p{round + 2}'))
            live.append(r.assistant(f'm{round + 2}', {'type': 'text', 'text': f'did task {round + 2}'}, 5))
        self.write_transcript(r.rows)
        every = self.source().turns()
        kept = [turn for turn in every if not turn.dropped]
        self.assertEqual([turn.prompt.content['text'][:20] for turn in kept],
                         ['Task 0', command[:20], 'Task 1', 'Task 2', 'Task 3', 'Task 4'])
        self.assertEqual([turn.dropped for turn in every if turn.dropped], ['the display-only command /compact'] * 3)
        ours = {row['uuid'] for record in Store(self.agent_dir).installed() for row in record['rows']}
        self.assertEqual(len(Store(self.agent_dir).installed()), 3)  # each install found and recorded
        read_back = {ref for turn in every for part in [turn.prompt, *turn.leaves] if part is not None for ref in part.refs}
        self.assertEqual(read_back & ours, set())  # nothing an install wrote is read as conversation
        self.assertEqual([text.count('review Thursday') for text in delivered], [1, 1, 1])  # never delivered twice

    def test_a_row_that_is_not_what_an_install_delivered_is_never_recorded_as_ours(self):
        """Every row an install record names is left out of what GOAT reads, and a record names rows by position after
        the boundary: a person's row stored among them would vanish from every later compaction."""
        from datetime import datetime
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        r = self.tasks(2)
        self.write_transcript(r.rows)
        events = []
        offered = [{'handle': row['uuid'], 'role': row['type']} for row in r.rows]
        self.assertEqual(entry.install(str(self.agent_dir), {'trigger': 'manual', 'offered': offered}, events.append), 0)
        messages = [event['message'] for event in events if event['event'] == 'message']
        r.clock = max(r.clock, datetime.now(START.tzinfo))
        r.boundary()
        r.user(messages[0]['text'], 'c', origin=None)
        r.user('And look at this too', 'q')  # the person's, stored among them: it carries an origin
        for index, message in enumerate(messages[1:]):
            if message['role'] == 'user':
                r.user(message['text'], 'c', origin=None)
            else:
                r.assistant(f'c-{index}', {'type': 'text', 'text': message['text']}, 0)
        self.write_transcript(r.rows)
        prompts = [turn.prompt.content['text'] for turn in self.source().turns() if not turn.dropped and turn.prompt]
        self.assertIn('And look at this too', prompts)
        recorded = Store(self.agent_dir).installed()
        self.assertEqual([len(record['rows']) for record in recorded], [1])  # the rows before it, and no more
        self.assertIn('is not the message it delivered', (self.agent_dir / 'compaction/build.log').read_text())

    def tasks(self, count=4):
        r = Rows()
        for index in range(count):
            r.user(f'Task {index}', f'p{index}')
            for step in range(3):
                r.assistant(f'm{index}-{step}', {'type': 'text', 'text': f'step {step} of task {index}'}, 5)
        return r

    def test_a_build_with_a_failed_turn_exits_1_and_ctrl_c_cancels_it(self):
        """mv2 compaction AGENT --build (qa-compaction): a failed turn must fail the command, or a script reads it as
        built, and Ctrl-C must stop the build and the run in flight, where it printed a traceback and went on
        building, and spending."""
        import signal, threading, time
        configure(self.root, {'harnesses': {'claude': {'enabled': True,
                                                       'builder': {'fallback_model': False, 'turn_retries': 0}}}})
        self.write_transcript(self.tasks(3).rows)
        command = compaction('command')
        build = dict(agent=self.agent_dir.name, scheduler='last_k_raw', k=0, budget=0, build=True)
        with patch.dict(os.environ, {'FAKE_MODE': 'refuse'}):
            result = command.run(self.root, **build)
        self.assertIs(result['ok'], False)  # mv2 exits 1 for a record with "ok": false
        self.assertEqual(len(result['build_failures']), 3)
        # Ctrl-C once a slow merge runs (the fake logs each call before it sleeps), not after a fixed time: the
        # reads before the build take as long as they take, and a Ctrl-C there is not the case this row is about.
        log = Path(os.environ['FAKE_LOG'])
        calls = len(log.read_text().splitlines()) if log.exists() else 0
        sent, stop = [], threading.Event()

        def interrupt_once_a_merge_runs():
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and not stop.is_set():
                if log.exists() and len(log.read_text().splitlines()) > calls:
                    sent.append(time.monotonic())
                    os.kill(os.getpid(), signal.SIGINT)
                    return
                stop.wait(0.05)
        with patch.dict(os.environ, {'FAKE_MODE': 'slow'}):
            waiter = threading.Thread(target=interrupt_once_a_merge_runs, daemon=True)
            waiter.start()
            try:
                result = command.run(self.root, **build)
            finally:  # a run that ends or raises before any merge must never leave a Ctrl-C for a later test
                stop.set()
                waiter.join(5)
        self.assertFalse(waiter.is_alive())
        self.assertTrue(sent, 'no merge started')
        self.assertLess(time.monotonic() - sent[0], 15)  # not the 30 s each slow merge takes
        self.assertEqual((result['ok'], result['build_failures']), (False, {'*': 'cancelled'}))
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)  # Ctrl-C means itself again

    def test_build_also_builds_the_span_summaries_a_compaction_would_use(self):
        """mv2 compaction AGENT --build readies what /compact needs: without the span summaries, /compact would still
        stop to build them; --plan then shows them built and the turns they stand for."""
        import time
        configure(self.root, {'harnesses': {'claude': {'enabled': True, 'builder': {'fallback_model': False}}}})
        self.write_transcript(self.tasks(3).rows)
        Store(self.agent_dir).mark_turn_end(str(int(time.time() * 1000)))  # all three turns have ended
        command, levels = compaction('command'), compaction('engine.levels')
        with patch.object(levels, 'BLOCK', 1):  # one turn a summary: turns 1 and 2 have one each, turn 3 follows
            result = command.run(self.root, agent=self.agent_dir.name, scheduler='last_k_raw', k=0, budget=0,
                                 build=True, plan=True)
        self.assertIs(result['ok'], True, result.get('build_failures'))
        self.assertEqual([(row['summary'], row['built']) for row in result['summaries']], [('1-1-1', True), ('1-2-2', True)])
        self.assertEqual([row.get('summary') for row in result['plan']], ['1–1', '2–2', None])

    def test_a_rewritten_reply_of_the_same_size_rebuilds_its_span_summary_through_claudes_reader(self):
        """Recheck of ccd513e, through the real reader: a transcript row rewritten in place keeps its UUID and size,
        and a summary checked by rows and sizes alone kept describing the old text."""
        import time
        configure(self.root, {'harnesses': {'claude': {'enabled': True, 'builder': {'fallback_model': False}}}})
        r = Rows()
        replies = []
        for index in range(200):
            r.user(f'Task {index}', f'p{index}')
            replies.append(r.assistant(f'm{index}', {'type': 'text', 'text': 'old'}, 5))
        self.write_transcript(r.rows)
        store = Store(self.agent_dir)
        store.mark_turn_end(str(int(time.time() * 1000)))
        source = self.source()
        settings = config.Settings(True, config.Schedule('last_k_raw', 0, 0), config.Builder(fallback_model=None))
        agent = pipeline.Agent(self.root, self.agent_dir, 'claude', settings, source)
        Reporter = compaction('engine.build').Reporter
        with patch.object(source, 'summarize', return_value='<summary>what turns 1-100 did</summary>') as summarize:
            pipeline.compact(agent, [], Reporter(store))
            self.assertEqual(summarize.call_count, 1)
            replies[0]['message']['content'][0]['text'] = 'new'  # same row, same size
            self.write_transcript(r.rows)
            self.assertEqual(source.turns()[0].leaves[0].content['text'], 'new')
            pipeline.compact(agent, [], Reporter(store))
            self.assertEqual(summarize.call_count, 2)

    def test_the_background_builder_and_compact_lay_span_summaries_over_the_same_turns(self):
        """Shao's review of PR #33: the background builder laid span summaries over the completed turns, /compact over
        every turn. A turn mv2 never marks finished (a typed /rename) shifts every position after it, so each side
        rejected the other's summaries and they rebuilt them at every /compact, for the rest of the session."""
        import time
        configure(self.root, {'harnesses': {'claude': {'enabled': True, 'builder': {'fallback_model': False}}}})
        r = Rows()
        r.user('Task 0', 'p0')
        r.assistant('m0', {'type': 'text', 'text': 'did task 0'}, 5)
        r.user('/rename better', 'p1')  # a typed command with no output row: mv2 never marks it finished
        for index in range(2, 7):
            r.user(f'Task {index}', f'p{index}')
            r.assistant(f'm{index}', {'type': 'text', 'text': f'did task {index}'}, 5)
        self.write_transcript(r.rows)
        store = Store(self.agent_dir)
        store.mark_turn_end(str(int(time.time() * 1000)))
        source = self.source()
        turns = pipeline.conversation(source.turns())
        self.assertIn('/rename better', [turn.prompt.content.get('text') for turn in turns if turn.prompt])
        self.assertNotIn(turns[1], source.completed(turns, store.turn_end()))  # the case: kept, never complete
        settings = config.Settings(True, config.Schedule('last_k_raw', 0, 0), config.Builder(fallback_model=None))
        agent = pipeline.Agent(self.root, self.agent_dir, 'claude', settings, source)
        Reporter, levels = compaction('engine.build').Reporter, compaction('engine.levels')
        with patch.object(levels, 'BLOCK', 1), patch.object(entry, '_agent', return_value=agent), \
                patch.object(source, 'summarize', return_value='<summary>what those turns did</summary>') as summarize:
            entry.worker(str(self.agent_dir))
            built = summarize.call_count
            self.assertGreater(built, 0)
            payload, stats = pipeline.compact(agent, [], Reporter(store))
            self.assertEqual(stats['span_summaries'], 6)  # turns 1-6, the /rename (turn 2) among them
            self.assertEqual(summarize.call_count, built)  # the background builder built all /compact uses
            entry.worker(str(self.agent_dir))
            pipeline.compact(agent, [], Reporter(store))
            self.assertEqual(summarize.call_count, built)  # and nothing is rebuilt, on either side

    def test_every_span_summary_run_ends_on_a_reply_whatever_its_last_part(self):
        """COMPACTION-11: mv2's run takes messages that end with an assistant message. A higher summary's context is
        all summaries (user messages), and a span can end on a prompt with no reply of its own (one interrupted
        before Claude replied); both were refused at every attempt, so every later /compact and --build failed for
        good."""
        import time
        configure(self.root, {'harnesses': {'claude': {'enabled': True, 'builder': {'fallback_model': False}}}})
        r = Rows()
        r.user('Task 0', 'p0')
        r.user('[Request interrupted by user]', 'p0', origin=None)  # stopped before any reply: a turn of a prompt alone
        r.user('And one more thing for task 0', 'q0')
        r.assistant('m0', {'type': 'text', 'text': 'did the follow-up'}, 5)
        for index in range(1, 11):
            r.user(f'Task {index}', f'p{index}')
            r.assistant(f'm{index}', {'type': 'text', 'text': f'did task {index}'}, 5)
        self.write_transcript(r.rows)
        Store(self.agent_dir).mark_turn_end(str(int(time.time() * 1000)))
        command, levels = compaction('command'), compaction('engine.levels')
        with patch.object(levels, 'BLOCK', 1):  # 12 turns: one summary of turns 1-10 (level 2), then one of turn 11
            result = command.run(self.root, agent=self.agent_dir.name, scheduler='last_k_raw', k=0, budget=0,
                                 build=True, plan=True)
        self.assertIs(result['ok'], True, result.get('build_failures'))
        self.assertEqual([(row['summary'], row['built']) for row in result['summaries']], [('2-1-10', True), ('1-11-11', True)])
        self.assertTrue((self.agent_dir / 'compaction/summaries/1-1-1.json').is_file())  # the prompt-only turn's own
        self.assertEqual(result['summaries_built'], 12)  # ten children, their parent and turn 11's: --build says so

    def install(self, offered):
        events = []
        code = entry.install(str(self.agent_dir), {'trigger': 'manual', 'offered': offered}, events.append)
        return code, events

    def guard(self):
        """The guard as Claude runs it for this session's /compact (PreCompact's input)."""
        event = {'session_id': self.session_id, 'trigger': 'manual', 'hook_event_name': 'PreCompact'}
        with patch.dict(os.environ, {'MV2_AGENT_DIR': str(self.agent_dir)}):
            return entry.guard(json.dumps(event))

    def test_below_the_rewrite_level_a_compaction_fails_with_the_fix_and_the_builder_waits(self):
        """A person who recorded a lower grant chose to be asked before histories are replaced: compacting anyway, or
        handing over to Claude's own, would override that choice, and a builder spending on trees nothing can install
        wastes tokens unseen."""
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        support = compaction('support')
        r = self.tasks()
        self.write_transcript(r.rows)
        live = [{'handle': row['uuid'], 'role': row['type']} for row in r.rows]
        log = Store(self.agent_dir).directory / 'build.log'
        with patch.object(support.MV, 'access', lambda universe=None: 'act'):
            for trigger in ('manual', 'auto'):
                with self.subTest(trigger=trigger):
                    events = []
                    code = entry.install(str(self.agent_dir), {'trigger': trigger, 'offered': live}, events.append)
                    self.assertEqual(code, 1, events)
                    self.assertEqual([event['event'] for event in events
                                      if event['event'] in ('message', 'result', 'unavailable', 'failed')], ['failed'])
                    self.assertIn('it has act access and needs rewrite; run mv2 plugins grant compaction rewrite',
                                  events[-1]['message'])
                    self.assertEqual(self.guard(), 2)  # Claude's own stays refused: never a fallback
            with patch.object(entry, 'worker', return_value=0) as worker, patch.object(entry.subprocess, 'Popen'):
                said = []
                entry.background(str(self.agent_dir), None, said.append)  # a turn end: never "building" meanwhile
                self.assertFalse(any(event.get('building') for event in said), said)
                entry.settle(str(self.agent_dir))
                entry.settle(str(self.agent_dir))
            worker.assert_not_called()
            self.assertEqual(log.read_text().count('the background builder waits'), 1)  # said once
        with patch.object(support.MV, 'access', lambda universe=None: 'rewrite'), \
                patch.object(entry, 'worker', return_value=0) as worker:
            entry.settle(str(self.agent_dir))
        worker.assert_called_once()
        self.assertIn('the background builder builds again', log.read_text())

    def test_a_transcript_missing_part_of_the_session_fails_that_compaction_and_claude_never_compacts_instead(self):
        """GOAT issue #2: installing from a transcript that doesn't cover the live session would replace the
        conversation with its tail, and handing the compaction to Claude ran the summary a person with tree
        compaction on chose against, every time, since such a record stays that way. It fails instead, and the
        guard keeps refusing Claude's own compaction, an allowance an older GOAT left behind included."""
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        r = self.tasks()
        live = [{'handle': row['uuid'], 'role': row['type']} for row in r.rows]
        for stored, why, said in (
                ([row for index, row in enumerate(r.rows) if index != 5], 'a row in task 1 was never stored',
                 'a row it never stored before 2026-09-01'),
                (r.rows[:-4], 'the last turn was never stored', "missing 4 of this session's messages"),
        ):
            for trigger in ('manual', 'auto'):
                with self.subTest(why, trigger=trigger):
                    self.write_transcript(stored)
                    events = []
                    code = entry.install(str(self.agent_dir), {'trigger': trigger, 'offered': live}, events.append)
                    self.assertEqual(code, 1, events)
                    self.assertEqual([event['event'] for event in events
                                      if event['event'] in ('message', 'result', 'unavailable', 'failed')], ['failed'])
                    self.assertIn(said, events[-1]['message'])
                    self.assertIn('/clear', events[-1]['message'])  # and what would let it compact again
                    self.assertTrue(Store(self.agent_dir).status().get('compact_failed'))
                    write(Store(self.agent_dir).directory / 'hand-over.json',  # as GOAT up to 7155a0c wrote it
                          {'reason': 'x', 'time': time.time(), 'trigger': trigger, 'session': self.session_id})
                    event = {'session_id': self.session_id, 'trigger': trigger, 'hook_event_name': 'PreCompact'}
                    with patch.dict(os.environ, {'MV2_AGENT_DIR': str(self.agent_dir)}):
                        self.assertEqual(entry.guard(json.dumps(event)), 2)

    def test_an_agent_launched_before_mv2_recorded_its_claude_home_compacts_in_its_own_session(self):
        """A Claude session running across the update has no recorded home: refusing it in its own session blocks
        /compact and Claude's own compaction until a resume, while a build from elsewhere can't tell which store."""
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        properties = read(self.agent_dir / 'properties.json')
        for key in ('native_session_home', 'native_storage_environment'):
            properties.pop(key)
        write(self.agent_dir / 'properties.json', properties)
        user = self.work / 'agent-user'
        rows = self.tasks(3).rows  # the first turn needs a tree: two merges, through the same store
        live = [{'handle': row['uuid'], 'role': row['type']} for row in rows]
        for inherited, store in ((str(self.config), self.config), ('relative-config', self.work / 'relative-config'),
                                 ('', user / '.claude'), (None, user / '.claude')):
            with self.subTest(CLAUDE_CONFIG_DIR=inherited):
                shutil.rmtree(self.agent_dir / 'compaction', ignore_errors=True)
                transcript = store / 'projects' / '-work' / f'{self.session_id}.jsonl'
                transcript.parent.mkdir(parents=True, exist_ok=True)
                transcript.write_text(''.join(json.dumps(row) + '\n' for row in rows))
                calls = len(self.calls())
                environment = {'HOME': str(user), 'MV2_AGENT_DIR': str(self.agent_dir),
                               **({} if inherited is None else {'CLAUDE_CONFIG_DIR': inherited})}
                with patch.dict(os.environ, environment):
                    if inherited is None:
                        os.environ.pop('CLAUDE_CONFIG_DIR')
                    code, events = self.install(live)
                self.assertEqual(code, 0, events)
                self.assertEqual(events[-1]['event'], 'result', events)
                self.assertEqual(len(self.calls()) - calls, 2)
                transcript.unlink()
        # Only this agent's own session may guess: elsewhere the inherited store is someone else's. The transcript
        # sits where a wrong guess would look, so accepting one would merge.
        transcript = self.config / 'projects' / '-work' / f'{self.session_id}.jsonl'
        transcript.parent.mkdir(parents=True, exist_ok=True)
        transcript.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        other = self.root / 'state/agents' / str(uuid4())  # another agent's pane
        other.mkdir(parents=True)
        alias = self.work / 'agent-alias'
        alias.symlink_to(self.agent_dir)  # this agent's folder by another path: still its own session
        for here, own in ((None, False), (str(other), False), (str(alias), True)):
            with self.subTest(MV2_AGENT_DIR=here):
                shutil.rmtree(self.agent_dir / 'compaction', ignore_errors=True)
                calls = len(self.calls())
                with patch.dict(os.environ, {'HOME': str(user), **({} if here is None else {'MV2_AGENT_DIR': here})}):
                    if here is None:
                        os.environ.pop('MV2_AGENT_DIR', None)  # a shell or the dashboard
                    code, events = self.install(live)
                if own:
                    self.assertEqual((code, events[-1]['event']), (0, 'result'), events)
                    self.assertEqual(len(self.calls()) - calls, 2)
                else:
                    self.assertEqual(code, 1, events)
                    self.assertEqual([event['event'] for event in events if event['event'] in ('message', 'result')], [])
                    self.assertIn('no record', events[-1]['message'])
                    self.assertEqual(len(self.calls()), calls)  # nothing merged

    def test_after_claudes_own_compaction_a_gap_behind_it_no_longer_matters(self):
        """Claude's own compaction (run while tree compaction was off) is how a broken transcript recovers, and its
        summary is then the only record of what is missing (COMPACTION-8, COMPACTION-10): dropping it loses that,
        and misreading it fails every later compaction. It comes first: mv2 also gives what is left from before it,
        here the end of a turn whose prompt is gone, and a conversation that opens with that makes no sense.
        Claude stores it after a typed /compact too, which the history keeps, so the summary joins that command."""
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        for typed in (False, True):
            with self.subTest(typed_compact=typed):
                r = self.tasks(3)
                kept = r.rows[-4:]  # Claude keeps the last turn verbatim
                stored = [row for index, row in enumerate(r.rows) if index != 2]  # the gap, in task 0
                before = r.parent  # a boundary's logical parent is the row before the /compact that asked for it
                command = r.user('/compact', 'pc')['uuid'] if typed else None
                summary_id = str(uuid4())
                r.add('system', subtype='compact_boundary', chained=False, logicalParentUuid=before,
                      compactMetadata={'trigger': 'manual', 'preservedMessages': {
                          'anchorUuid': summary_id, 'uuids': [row['uuid'] for row in kept]}})
                summary = r.add('user', 'px', uuid=summary_id, isCompactSummary=True,
                                message={'role': 'user', 'content': 'This session is being continued: tasks 0 to 2.'})
                r.user('Task 3', 'p3')
                r.assistant('m3', {'type': 'text', 'text': 'step 0 of task 3'}, 5)
                stored += r.rows[len(stored) + 1:]
                self.write_transcript(stored)
                live = [summary, *kept, *r.rows[-2:]]
                source = self.source()
                turns = [turn for turn in source.turns() if not turn.dropped]
                texts = [turn.prompt.content['text'] if turn.prompt else None for turn in turns]
                self.assertEqual([texts[0], *texts[-2:]], ['This session is being continued: tasks 0 to 2.', 'Task 2', 'Task 3'])
                held = {row['uuid'] for row in stored if row['type'] != 'system' and row['uuid'] in source.order} - {command}
                self.assertEqual({ref for turn in turns for leaf in [turn.prompt, *turn.leaves] if leaf for ref in leaf.refs},
                                 held)  # nothing mv2 gives is left out, the rest of tasks 0 and 1 between them included
                code, events = self.install([{'handle': row['uuid'], 'role': row['type']} for row in live])
                self.assertEqual(code, 0, events)
                self.assertEqual(events[-1]['event'], 'result', events)
                self.assertEqual(next(event['message']['text'] for event in events if event['event'] == 'message'),
                                 'This session is being continued: tasks 0 to 2.')

    def test_right_after_claudes_own_compaction_kept_its_last_turn_a_tree_compaction_still_reads_it_all(self):
        """Seen live (2026-11-13, Claude 2.1.323): an idle compaction keeps the last turn (preservedSegment), whose rows
        come after Claude's summary in the live session but keep their old parents on disk. Until a new message, the
        newest live message is a kept row; read back from it, the history skipped the boundary and the summary, and
        every tree compaction of the session failed with a live message "missing"."""
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        r = self.tasks(3)
        kept = r.rows[-4:]  # the last turn, kept verbatim
        before = r.parent
        summary_id = str(uuid4())
        r.add('system', subtype='compact_boundary', chained=False, logicalParentUuid=before,
              compactMetadata={'trigger': 'auto', 'preservedSegment': {
                  'headUuid': kept[0]['uuid'], 'anchorUuid': summary_id, 'tailUuid': kept[-1]['uuid']},
                  'preservedMessages': {'anchorUuid': summary_id, 'uuids': [row['uuid'] for row in kept],
                                        'allUuids': [row['uuid'] for row in kept]}})
        summary = r.add('user', 'px', uuid=summary_id, isCompactSummary=True,
                        message={'role': 'user', 'content': 'This session is being continued: tasks 0 to 1.'})
        r.add('system', subtype='informational', content='Compacted while idle, before the prompt cache expired')
        self.write_transcript(r.rows)
        # The live session: Claude's summary, then the kept turn, whose last message is the newest one.
        live = [summary] + [row for row in kept if row['type'] in ('user', 'assistant')]
        code, events = self.install([{'handle': row['uuid'], 'role': row['type']} for row in live])
        self.assertEqual(code, 0, events)
        self.assertEqual(events[-1]['event'], 'result', events)

    def test_a_documented_failure_is_reported_without_unexpected_error(self):
        """The skip message is what the person reads; "unexpected error" sends them to look for a bug."""
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        r = self.tasks(2)
        live = [{'handle': row['uuid'], 'role': row['type']} for row in r.rows]
        self.write_transcript(r.rows)
        (self.agent_dir / 'compaction').mkdir(exist_ok=True)
        (self.agent_dir / 'compaction' / 'config.json').write_text('{"scheduler": "unif')
        code, events = self.install(live)
        self.assertNotEqual(code, 0)
        self.assertIn('config.json', events[-1]['message'])
        self.assertNotIn('unexpected error', events[-1]['message'])
        (self.agent_dir / 'compaction' / 'config.json').unlink()
        from multiverse.harnesses.claude.transcripts import project_key
        mine = self.config / 'projects' / project_key(str(self.work))  # the folder Claude writes this session in
        mine.mkdir()
        mine.chmod(0o000)
        self.addCleanup(mine.chmod, 0o755)
        code, events = self.install(live)
        self.assertNotEqual(code, 0)
        self.assertIn("can't be read", events[-1]['message'])
        self.assertNotIn('unexpected error', events[-1]['message'])

    def test_a_crash_or_an_unwritable_folder_is_reported_as_a_failure_never_as_compaction_off(self):
        """An install that dies with nothing on stdout reads to the hook as mv2 refusing a plugin that is off: it
        hands /compact to Claude while the guard, rightly seeing compaction on, blocks it, so nothing compacts."""
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        r = self.tasks(2)
        live = [{'handle': row['uuid'], 'role': row['type']} for row in r.rows]
        self.write_transcript(r.rows)
        folder = self.agent_dir / 'compaction'
        folder.mkdir(exist_ok=True)
        with self.subTest('its folder cannot be written (EACCES, a full disk)'):
            folder.chmod(0o500)
            self.addCleanup(folder.chmod, 0o755)
            code, events = self.install(live)
            item = self.agent_dir / 'status-items' / 'compaction.txt'
            shown = item.read_text() if item.exists() else ''
            # What the hook runs next: a status refresh right away, then the turn-end helper. Neither may exit 1
            # with nothing on stdout (the hook reads that as compaction off), nor drop "/compact failed".
            with patch('sys.stdout', new=io.StringIO()):
                refreshed = entry.main(['status', '--agent-dir', str(self.agent_dir)])
                ended = entry.main(['background', '--agent-dir', str(self.agent_dir), '--turn-ended', '1'])
            after = item.read_text() if item.exists() else ''
            folder.chmod(0o755)
            self.assertEqual(code, 1)
            self.assertEqual(events[-1]['event'], 'failed', events)
            self.assertIn('install.lock', events[-1]['message'])
            self.assertIn('/compact failed', shown)  # the status line says so, though its flag can't be stored
            self.assertEqual((refreshed, ended), (0, 0))
            self.assertIn('/compact failed', after)

    def test_after_a_rewind_the_live_branch_is_the_conversation(self):
        """After a rewind with no new prompt the newest row is the abandoned branch: compacting from it would put
        back what the person rewound away."""
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        r = self.tasks(3)
        self.write_transcript(r.rows)
        live = [{'handle': row['uuid'], 'role': row['type']} for row in r.rows[:-4]]  # rewound to before task 2
        code, events = self.install(live)
        self.assertEqual(code, 0, events)
        self.assertEqual(events[-1]['event'], 'result', events)
        texts = ' '.join(str(event['message'].get('text')) for event in events if event['event'] == 'message')
        self.assertIn('Task 1', texts)
        self.assertNotIn('Task 2', texts)

    def test_a_compaction_reads_what_claude_stored_after_the_last_message_it_hands_over(self):
        """Claude hands session.compact its user and assistant rows only (2.1.346). An inbox run typed right before
        /compact (qa-compaction's COMPACTION-12) and a steer that arrived right before an automatic compaction are
        stored after the last of them: read back from that message, they were left out without a word, the steer
        before the agent ever saw it. After a rewind with no new prompt the newest rows are the abandoned branch,
        which must stay out, from the message rewound to: a steer is one too, though it is no row Claude hands over.
        A meta row (/context's output, a command's caveat) is never handed over, live or not, so it starts no branch."""
        def inbox(r):
            r.add('system', subtype='local_command', content='<command-name>/multiverse</command-name>\n'
                  '<command-message>multiverse</command-message>\n<command-args></command-args>')
            r.add('system', subtype='local_command', content='<local-command-stdout>The review is on Friday</local-command-stdout>')

        def context(r):
            r.add('system', subtype='local_command', content='<command-name>/context</command-name>')
            r.add('system', subtype='local_command', content='<local-command-stdout>usage</local-command-stdout>',
                  isDisplayOnly=True)
            r.user('## Context Usage', None, isMeta=True)
            inbox(r)

        def steer(r):
            r.user('Wait for it', 'pw')
            r.assistant('mw', {'type': 'tool_use', 'id': 'tw', 'name': 'Bash', 'input': {'command': 'sleep 9'}})
            r.result('tw', 'slept', 'pw')
            r.add('attachment', attachment={'type': 'queued_command', 'commandMode': 'prompt', 'prompt': 'Also mention TEAL',
                                            'origin': {'kind': 'plugin', 'name': 'multiverse', 'asUser': True}})

        def answer(r):
            r.assistant('ma', {'type': 'text', 'text': 'Abandoned too'}, 5)

        def shell(r):
            r.user('<local-command-caveat>Abandoned caveat</local-command-caveat>', 'pa', isMeta=True)
            r.user('<bash-input>echo Abandoned</bash-input>', 'pa')
            answer(r)

        for name, last, rewound, kept, left in (
                ('an inbox run typed last', inbox, None, 'Friday', 'Abandoned'),
                ('an inbox run typed after /context', context, None, 'Friday', 'Abandoned'),
                ('a steer not yet answered', steer, None, 'TEAL', 'Abandoned'),
                ('a rewind to a shell command after an inbox run', inbox, shell, 'Friday', 'Abandoned'),
                ('a rewind to a steer the agent had answered', steer, answer, 'Wait for it', 'TEAL')):
            with self.subTest(name):
                r = self.tasks(1)
                last(r)
                live = len(r.rows)
                if rewound:
                    rewound(r)
                self.write_transcript(r.rows)
                turns = self.source().turns([{'handle': row['uuid'], 'role': row['type']} for row in r.rows[:live]
                                             if row['type'] in ('user', 'assistant') and not row.get('isMeta')])
                texts = json.dumps([leaf.content for turn in turns if not turn.dropped for leaf in [turn.prompt, *turn.leaves]])
                self.assertIn(kept, texts)
                self.assertNotIn(left, texts)
                self.assertNotIn('Abandoned', texts)

    def test_a_pane_running_another_claude_session_fails_its_compaction(self):
        """After an in-pane /resume the live session isn't the one mv2 recorded, so compaction can't read it; it
        fails naming the session, and the guard refuses Claude's own compaction of it (GOAT issue #2)."""
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        r = self.tasks(2)
        self.write_transcript(r.rows)
        resumed = str(uuid4())  # the session the pane runs now
        for trigger in ('manual', 'auto'):
            with self.subTest(trigger=trigger):
                events = []
                live = [{'handle': str(uuid4()), 'role': 'user'}]
                code = entry.install(str(self.agent_dir), {'trigger': trigger, 'offered': live, 'session': resumed},
                                     events.append)
                self.assertEqual(code, 1, events)
                self.assertEqual(events[-1]['event'], 'failed', events)
                self.assertIn(resumed[:8], events[-1]['message'])
                event = {'session_id': resumed, 'trigger': trigger, 'hook_event_name': 'PreCompact'}
                with patch.dict(os.environ, {'MV2_AGENT_DIR': str(self.agent_dir)}):
                    self.assertEqual(entry.guard(json.dumps(event)), 2)

    def test_a_compactions_outcome_never_overwrites_a_newer_attempts(self):
        """The reviewer: a success writes its outcome after releasing the install lock and emitting its result, so a
        newer attempt can fail in between, and the older success then cleared "/compact failed" for good."""
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        rows = self.tasks(2).rows
        self.write_transcript(rows)
        offered = [{'handle': row['uuid'], 'role': row['type']} for row in rows]
        store, nested = Store(self.agent_dir), []

        def emit(event):
            if event['event'] == 'result':  # attempt 10 starts and fails (another session) as attempt 9 finishes
                code = entry.install(str(self.agent_dir), {'trigger': 'manual', 'attempt': 10, 'offered': offered,
                                                           'session': str(uuid4())}, nested.append)
                self.assertEqual((code, store.status().get('attempt'), store.status().get('compact_failed')),
                                 (1, 10, True), nested)
        self.assertEqual(entry.install(str(self.agent_dir), {'trigger': 'manual', 'attempt': 9, 'offered': offered},
                                       emit), 0, nested)
        self.assertEqual((store.status().get('attempt'), store.status().get('compact_failed')), (10, True))

    def test_an_older_failure_never_repaints_the_status_line_after_a_newer_success(self):
        """The reviewer: a failure passed "/compact failed" to its own status-line write even when a newer attempt
        had succeeded in between, so the item said failed while the stored outcome said it worked. Both a failure
        (bad arguments, before the lock) and one of settings that can't run a compaction; and a failure whose flag
        could not be stored, which shows it anyway, unless a newer attempt is on record when the item is written."""
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        rows = self.tasks(2).rows
        self.write_transcript(rows)
        offered = [{'handle': row['uuid'], 'role': row['type']} for row in rows]
        store, item = Store(self.agent_dir), self.agent_dir / 'status-items' / 'compaction.txt'
        real_status, real_agent = entry.status, entry._agent
        newer = lambda: entry.install(str(self.agent_dir), {'trigger': 'manual', 'attempt': 10, 'offered': offered},
                                      lambda event: None)
        real_mark = Store.mark_failed

        def mark_failed(instance, attempt):  # attempt 9's flag can't be stored, for the third case
            if attempt == 9:
                raise OSError('stand-in: the old failure could not be written')
            return real_mark(instance, attempt)
        for case in ('a failure', 'settings that cannot run', 'a failure that could not be stored'):
            with self.subTest(case):
                store.note_attempt(0)
                started, ran = [], []

                def run_newer():  # marked started first: the newer install runs through these same patches
                    started.append(True)
                    ran.append(newer())

                def status(agent, *args, **options):  # attempt 10 succeeds between 9's flag and its item write
                    unstored = case == 'a failure that could not be stored' and store.status().get('attempt') == 9
                    if not started and (store.status().get('compact_failed') or unstored):
                        run_newer()
                    return real_status(agent, *args, **options)

                def open_agent(directory):
                    if not started:  # attempt 9 finds its settings unusable; attempt 10 doesn't
                        raise entry.settings_file.Unusable('stand-in refusal')
                    return real_agent(directory)

                def emit(event):
                    if case == 'settings that cannot run' and event['event'] == 'failed' and not started:
                        run_newer()
                request = {'trigger': 'manual', 'attempt': 9, 'offered': offered}
                if case == 'a failure':
                    with patch.object(entry, 'status', side_effect=status):
                        code = entry.install(str(self.agent_dir), {**request, 'instructions': '--unknown-argument'},
                                             emit)
                elif case == 'a failure that could not be stored':
                    with patch.object(entry, 'status', side_effect=status), patch.object(Store, 'mark_failed', new=mark_failed):
                        code = entry.install(str(self.agent_dir), {**request, 'instructions': '--unknown-argument'},
                                             emit)
                else:
                    with patch.object(entry, '_agent', side_effect=open_agent):
                        code = entry.install(str(self.agent_dir), request, emit)
                self.assertEqual((code, ran), (1, [0]))
                self.assertEqual((store.status().get('attempt'), store.status().get('compact_failed')), (10, False))
                self.assertNotIn('/compact failed', item.read_text())
                Store(self.agent_dir).set_compact_failed(False)
                with store._status() as stored:  # the next case starts its attempts over
                    stored.pop('attempt', None)

    def test_claudes_own_compaction_once_tree_compaction_is_off_clears_compact_failed(self):
        """With tree compaction turned off after a failed /compact, Claude's compaction succeeded, yet "/compact
        failed" stayed on the status line: the line said the agent could not compact when it just had."""
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        self.write_transcript(self.tasks(2).rows)
        Store(self.agent_dir).set_compact_failed(True)
        item = self.agent_dir / 'status-items' / 'compaction.txt'
        with patch('sys.stdout', new=io.StringIO()):
            entry.main(['status', '--agent-dir', str(self.agent_dir)])
            self.assertIn('/compact failed', item.read_text())
            self.assertEqual(entry.main(['status', '--agent-dir', str(self.agent_dir), '--compacted']), 0)
        self.assertNotIn('/compact failed', item.read_text())
        self.assertFalse(Store(self.agent_dir).status().get('compact_failed'))
        # The hook saw a failure the helper didn't record (it ran out of time; its stopped helper recorded a cancel):
        # it counts unless a newer attempt has started (the reviewer: a late mark undid a newer success).
        store = Store(self.agent_dir)
        store.note_attempt(9)  # attempt 9 started, and succeeded
        for attempt, failed in ((8, False), (10, True)):
            with patch('sys.stdout', new=io.StringIO()):
                self.assertEqual(entry.main(['status', '--agent-dir', str(self.agent_dir),
                                             '--compact-failed', str(attempt)]), 0)
            self.assertEqual(('/compact failed' in item.read_text(), store.status().get('compact_failed')),
                             (failed, failed), attempt)
        # qa-compaction: with the agent's compaction folder read-only the mark can't be stored, and the line kept no
        # failure; it shows it anyway, unless a newer attempt is on record when the item is written.
        store.clear_failed(11)
        real_mark = Store.mark_failed

        def unwritable(instance, attempt):
            raise OSError('stand-in: the compaction folder is read-only')
        for attempt, shown in ((10, False), (12, True)):
            with patch('sys.stdout', new=io.StringIO()), patch.object(Store, 'mark_failed', new=unwritable):
                self.assertEqual(entry.main(['status', '--agent-dir', str(self.agent_dir),
                                             '--compact-failed', str(attempt)]), 0)
            self.assertEqual('/compact failed' in item.read_text(), shown, attempt)
        self.assertIs(Store.mark_failed, real_mark)
        # The reviewer: Claude's own compaction's clear (--compacted) was unconditional, so an older one landing after
        # a newer failure removed it; it carries its attempt now.
        store.mark_failed(13)
        for attempt, failed in ((12, True), (14, False)):
            with patch('sys.stdout', new=io.StringIO()):
                self.assertEqual(entry.main(['status', '--agent-dir', str(self.agent_dir), '--compacted', str(attempt)]), 0)
            self.assertEqual(('/compact failed' in item.read_text(), store.status().get('compact_failed')),
                             (failed, failed), attempt)


if __name__ == '__main__':
    unittest.main()
