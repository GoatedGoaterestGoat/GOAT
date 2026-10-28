"""Claude's compaction protocol: transcript reading across compactions, merges through a fake `claude`,
rendering for the mod's hook, launch settings and an install end to end. No model is called."""
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import unittest
from unittest.mock import patch
from uuid import uuid4

from compaction_support import PLUGIN, BaseTest, compaction, configure, plugin_path, unswitched
from multiverse import harnesses
from multiverse.harnesses.types import LaunchContext, SessionHandle
from multiverse.store import read, write


entry, config, pipeline = (compaction(f'engine.{name}') for name in ('actions', 'config', 'pipeline'))
Leaf, Node = compaction('engine.model').Leaf, compaction('engine.model').Node
MergeError = compaction('engine.protocol').MergeError
Store = compaction('engine.store').Store
ClaudeCompaction, TranscriptError = compaction('sources.claude').ClaudeCompaction, compaction('sources.claude').TranscriptError
project_key, could_hold = compaction('sources.claude').project_key, compaction('sources.claude').could_hold
merge, render, transcript = (compaction(f'sources.claude.{name}') for name in ('merge', 'render', 'transcript'))

START = datetime(2026, 9, 1, tzinfo=timezone.utc)

FAKE_CLAUDE = r'''#!{python}
import json, os, re, sys

argv = sys.argv[1:]
session = argv[argv.index('--resume') + 1]
slug = re.sub(r'[^a-zA-Z0-9]', '-', os.getcwd())
store = os.environ.get('CLAUDE_CONFIG_DIR') or os.path.join(os.environ['HOME'], '.claude')  # as Claude finds it
path = os.path.join(store, 'projects', slug, session + '.jsonl')
rows = [json.loads(line) for line in open(path)]
thinking = any(isinstance(block, dict) and block.get('type') == 'thinking'
               for row in rows for block in (row.get('message', {{}}).get('content') or []) if isinstance(row.get('message', {{}}).get('content'), list))
instruction = argv[argv.index('-p') + 1]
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
if mode == 'refuse':
    print(json.dumps({{'type': 'result', 'is_error': True, 'stop_reason': 'refusal', 'api_error_status': None,
                      'result': "API Error: the model's safeguards flagged this message"}}))
    sys.exit(1)
if mode == 'merge':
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
    ids['built'] = r.user('First task', 'p6')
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
        harness = mv.harness_info(self.root, 'claude', agent=mv.universe(self.root).agent(self.agent_dir.name))
        session = api.SessionInfo(self.root, self.agent_dir.name, 'claude', 'claude', self.session_id,
                                  workspace=str(self.work))
        return ClaudeCompaction(harness, session)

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
    def test_history_crosses_both_compactions_without_their_rows(self):
        """History is read across Claude's compactions and ours, leaving out the rows our install added, and stops
        when an install has no record of them; misreading either loses turns or feeds our summary back as the
        conversation."""
        r, ids = conversation()
        self.write_transcript(r.rows)
        with self.assertRaisesRegex(TranscriptError, 'no record of the rows it added'):
            self.source().turns()  # our boundary, with no payload saved: its rows cannot be told from the conversation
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

    def test_a_folder_that_could_hold_the_session_but_is_a_broken_link_or_gone_is_never_read_as_absent(self):
        """claude-support, after eeadbce and 4010f67: DirEntry.is_dir() is false for a dangling link, and for a folder
        gone before a typeless listing's type lookup, and a folder removed before its search raised FileNotFoundError,
        so each was passed over and an older copy (a history missing its newest turns) or "not written yet" was read."""
        r = Rows()
        r.user('first', 'p0')
        r.assistant('m0', {'type': 'text', 'text': 'answer'}, 5)
        older = self.write_transcript(r.rows)  # in another directory's folder: an older copy
        # Older for certain: a coarse file-system clock (ext4 on many Linux kernels) can give two files written
        # back to back the same mtime, and the newest copy is then picked by path, and '-work' sorts last.
        os.utime(older, (1_000_000_000, 1_000_000_000))
        projects = self.config / 'projects'
        here = projects / project_key(str(self.work))  # where Claude writes this session's newest copy
        real = self.work / 'moved-project'
        real.mkdir()
        (real / f'{self.session_id}.jsonl').write_text(older.read_text())

        class Listed(list):  # os.scandir's result as listed before the folder went: iterable, and a context manager
            def __enter__(self):
                return self

            def __exit__(self, *error):
                return False

        class Untyped:  # an entry from a listing that gave no types (DT_UNKNOWN): typed only by a later lookup
            def __init__(self, entry):
                self.name, self.path = entry.name, entry.path

            def is_dir(self):
                return False  # the lookup found nothing: the folder had gone

            def is_symlink(self):
                return False

        def gone_mid_listing(untyped=False):
            here.mkdir()
            listed = Listed(Untyped(entry) if untyped else entry for entry in os.scandir(projects))
            shutil.rmtree(here)
            return listed
        scandir = os.scandir
        for case in ('dangling link', 'looping link', 'gone mid-listing', 'gone before its type is read', 'healthy link'):
            with self.subTest(case):
                if here.is_symlink() or here.exists():
                    here.unlink() if here.is_symlink() else shutil.rmtree(here)
                if case == 'dangling link':
                    here.symlink_to(self.work / 'renamed-away')
                elif case == 'looping link':
                    here.symlink_to(here)
                elif case == 'healthy link':
                    here.symlink_to(real)
                if case.startswith('gone'):
                    listed = gone_mid_listing(untyped=case == 'gone before its type is read')
                    with patch('os.scandir', lambda path: listed if Path(path) == projects else scandir(path)):
                        with self.assertRaisesRegex(TranscriptError, "can't be read"):
                            self.source().transcript_path()
                elif case == 'healthy link':
                    self.assertEqual(self.source().transcript_path(), here / f'{self.session_id}.jsonl')
                else:
                    with self.assertRaisesRegex(TranscriptError, "can't be read"):
                        self.source().transcript_path()  # never the older copy

    def test_a_project_folder_that_cannot_be_searched_is_never_read_as_no_transcript_or_an_older_copy(self):
        """40c6f96, e9e087e: glob skips a folder it cannot search without saying so, which read as an older copy (a
        history missing its newest turns), while an unrelated unreadable folder must never stop compaction."""
        # Python's glob skips folders it cannot search, without saying so. A session resumed from another
        # directory has a copy in each project folder; the newest is the conversation.
        r = Rows()
        r.user('first', 'p0')
        r.assistant('m0', {'type': 'text', 'text': 'answer'}, 5)
        older = self.write_transcript(r.rows)
        os.utime(older, (1_000_000_000, 1_000_000_000))
        r.user('second', 'p1')
        r.assistant('m1', {'type': 'text', 'text': 'answer'}, 5)
        newer = self.config / 'projects' / project_key(str(self.work)) / f'{self.session_id}.jsonl'
        newer.parent.mkdir(parents=True)
        newer.write_text(''.join(json.dumps(row) + '\n' for row in r.rows))
        self.assertEqual(self.source().transcript_path(), newer)
        # Another directory's folder that can't be read (another tester's scratch folder, a root-owned folder left
        # by `sudo claude`) cannot hold this session: it must never stop compaction.
        unrelated = self.config / 'projects' / '-private-tmp-scratch'
        unrelated.mkdir()
        unrelated.chmod(0o000)
        self.addCleanup(unrelated.chmod, 0o755)
        self.assertEqual(self.source().transcript_path(), newer)
        newer.parent.chmod(0o000)
        self.addCleanup(newer.parent.chmod, 0o755)
        with self.assertRaisesRegex(TranscriptError, "can't be read"):
            self.source().transcript_path()  # not the older copy, a history missing turn 'second'
        older.unlink()
        with self.assertRaisesRegex(TranscriptError, "can't be read"):
            self.source().transcript_path()  # not "Claude has not written a transcript yet"
        newer.parent.chmod(0o755)
        newer.unlink()
        with self.assertRaisesRegex(TranscriptError, 'has not written a transcript'):
            self.source().transcript_path()
        (self.config / 'projects').chmod(0o000)
        self.addCleanup((self.config / 'projects').chmod, 0o755)
        with self.assertRaisesRegex(TranscriptError, "can't be read"):
            self.source().transcript_path()

    def test_a_folder_name_could_hold_the_session_only_as_claude_names_the_workspace_folder(self):
        """Claude's folder naming is lossy and Bun-specific, and a wrong "no" reads an older copy as the conversation."""
        # The table the Claude adapter tests too: Bun replaces UTF-16 code units after NFC, and past 200 units adds
        # a hash only Bun can compute, so a long name is matched by its first 200 plus "-".
        for path, key in (('/Users/x/proj', '-Users-x-proj'), ('/private/tmp/claude-501/-Users-x', '-private-tmp-claude-501--Users-x'),
                          ('/w/run-2.1.289', '-w-run-2-1-289'), ('/w/caf\u00e9', '-w-caf-'), ('/w/cafe\u0301', '-w-caf-'),
                          ('/w/\U0001F600', '-w---')):
            with self.subTest(path=path):
                self.assertEqual(project_key(path), key)
        long = '/' + 'a' * 229  # 230 code units
        for name, workspace, holds in (
                ('-Users-x-proj', '/Users/x/proj', True), ('-users-X-PROJ', '/Users/x/proj', True),
                ('-Users-x-proj--claude-worktrees-a', '/Users/x/proj', True),
                ('-Users-x-proj-old', '/Users/x/proj', True),  # a sibling over-blocks: rare and safe
                ('-Users-x-other', '/Users/x/proj', False), ('-private-tmp-scratch', '/Users/x/proj', False),
                ('-Users-x-pro', '/Users/x/proj', False),
                (project_key(long)[:200] + '-1x2y3z', long, True), ('-' + 'a' * 199 + 'b-1x2y3z', long, False),
                ('-Users-x-other', None, True), ('-Users-x-other', 'relative/proj', True)):  # no usable workspace
            with self.subTest(name=name[:40], workspace=(workspace or '')[:20]):
                self.assertIs(could_hold(name, workspace), holds)

    def test_a_turn_is_completed_only_once_claude_has_stored_its_end(self):
        """COMPACTION-3: a turn counts as completed only once the turn-end marker is past its start and Claude has
        stored its end; otherwise a turn is counted, and built, by its tool call alone ("trees 30/30")."""
        r = Rows()
        for index in range(3):
            r.user(f'prompt {index}', f'p{index}')
            r.assistant(f'm{index}', {'type': 'text', 'text': 'answer'}, 5)
            r.add('system', subtype='turn_duration', content='')
        self.write_transcript(r.rows)
        source = self.source()
        turns = source.turns()
        ended = datetime.fromisoformat(r.rows[3]['timestamp']) + timedelta(seconds=1)
        self.assertEqual(len(source.completed(turns, str(int(ended.timestamp() * 1000)))), 2)
        self.assertEqual(len(source.completed(turns, str(int(r.clock.timestamp() * 1000) + 1))), 3)
        self.assertEqual(len(source.completed(turns, None)), 2)
        # Claude writes a turn's final reply and its turn_duration row after the Stop hooks ran: at the turn end
        # the turn can look like its tool call alone (one leaf, which would count as its own tree).
        r = Rows()
        r.user('first', 'p0')
        r.assistant('m0', {'type': 'text', 'text': 'answer'}, 5)
        r.add('system', subtype='turn_duration', content='')
        r.user('run ls', 'p1')
        r.assistant('m1', {'type': 'tool_use', 'id': 'tu1', 'name': 'Bash', 'input': {'command': 'ls'}}, 5)
        r.result('tu1', 'a b', 'p1')
        self.write_transcript(r.rows)
        source = self.source()
        marker = str(int(r.clock.timestamp() * 1000) + 1000)
        turns = source.turns()
        self.assertEqual([turn.id for turn in source.completed(turns, marker)], ['p0'])
        self.assertTrue(source.storing(turns, marker))
        r.assistant('m2', {'type': 'text', 'text': 'done'}, 5)
        r.add('system', subtype='turn_duration', content='')
        self.write_transcript(r.rows)
        turns = source.turns()
        self.assertEqual([turn.id for turn in source.completed(turns, marker)], ['p0', 'p1'])
        self.assertFalse(source.storing(turns, marker))
        # Without a marker, the newest turn may still be running, stored or not.
        self.assertEqual([turn.id for turn in source.completed(turns, None)], ['p0'])

    def test_display_command_turns_are_dropped_and_every_other_turn_is_kept(self):
        """Which command turns are display-only (/compact, /context, /multiverse list or help) and which are
        conversation (/rename, inbox and send runs, "/compactly ..."), in both of Claude's storage formats; dropping a
        real turn loses it silently."""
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
        turns = transcript.turns(r.rows, set())
        self.assertEqual([(t.prompt.content['text'][:20], bool(t.dropped)) for t in turns],
                         [('Real work', False), ('/compact', True), ('/compact keep the pl', True),
                          ('<local-command-cavea', True), ('/rename better', False),
                          ('/compactly is not a ', False)])
        self.assertEqual([leaf.content['text'] for leaf in turns[-1].leaves], ['after'])  # older command rows go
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
        run('', 'commands/help: the catalog')
        run('help', 'Running help.')
        r.user('Explain this universe.', 'p2')  # the prompt /multiverse help submitted
        r.assistant('m2', {'type': 'text', 'text': 'It has a help command.'}, 5)
        turns = transcript.turns(r.rows, set())
        self.assertEqual(len(turns), 4)
        self.assertEqual([t.dropped for t in turns], [None] * 4)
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
        self.assertEqual([t.dropped for t in transcript.turns(old.rows, set())],
                         ['the display-only command /multiverse list', None,
                          'the display-only command /multiverse help', 'the display-only command /compact'])

    def test_the_walk_keeps_parallel_tool_calls_and_leaves_out_rewound_branches_and_sidechains(self):
        """Claude links parallel tool results as branches (v1's reader lost them, baa41ec), and a rewind or a sidechain
        as branches too; the walk must keep the one and leave out the others, silently wrong otherwise."""
        r = Rows()
        r.user('Run three', 'p1')
        calls = [r.assistant('m1', {'type': 'tool_use', 'id': f'tu{n}', 'name': 'Bash', 'input': {'command': f'c{n}'}}, 9)
                 for n in range(3)]
        for n in (2, 0, 1):  # each result hangs off its own call; the last one continues the chain
            r.parent = calls[n]['uuid']
            r.result(f'tu{n}', f'out{n}', 'p1')
        r.assistant('m2', {'type': 'text', 'text': 'done'}, 3)
        turns = transcript.turns(r.rows, set())
        self.assertEqual([leaf.preview for leaf in turns[0].leaves],
                         ['Bash(c0) -> out0', 'Bash(c1) -> out1', 'Bash(c2) -> out2', 'done'])
        r = Rows()
        r.user('keep', 'p1')
        fork = r.parent
        r.assistant('m1', {'type': 'text', 'text': 'abandoned'}, 5)
        r.parent = fork
        r.assistant('m2', {'type': 'text', 'text': 'kept'}, 5)
        r.add('user', 'p9', isSidechain=True, message={'role': 'user', 'content': 'side'})
        turns = transcript.turns(r.rows, set())
        self.assertEqual([[leaf.content['text'] for leaf in t.leaves] for t in turns], [['kept']])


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
    def test_claude_results_are_read_as_merges_or_failures_of_the_right_kind(self):
        """The failure kind decides the retry policy: a usage limit read as a rate limit spins, an overload or a dropped
        connection read as a failure gives up."""
        ok = json.dumps({'is_error': False, 'result': 'Sure.\n```json\n{"start": 1, "end": 3, "summary": "x"}\n```'})
        self.assertEqual(merge.interpret(0, ok, ''), merge.Merge(1, 3, 'x'))
        cases = [(1, {'is_error': True, 'api_error_status': 429, 'result': 'rate_limit_error'}, 'rate_limit'),
                 (1, {'is_error': True, 'api_error_status': 529, 'result': 'Overloaded'}, 'rate_limit'),
                 (1, {'is_error': True, 'api_error_status': 500, 'result': 'Internal'}, 'rate_limit'),
                 (1, {'is_error': True, 'api_error_status': 429, 'result': "You've hit your limit · resets 3am"}, 'usage_limit'),
                 (1, {'is_error': True, 'stop_reason': 'refusal', 'result': '[reasoning_extraction]'}, 'refused'),
                 (0, {'is_error': False, 'result': 'no json here'}, 'invalid'),
                 (0, {'is_error': False, 'result': '{"start": 0}'}, 'invalid'),
                 (1, {'is_error': True, 'api_error_status': 400, 'result': 'bad request'}, 'failed')]
        for code, envelope, kind in cases:
            with self.subTest(envelope=envelope):
                with self.assertRaises(MergeError) as caught:
                    merge.interpret(code, json.dumps(envelope), '')
                self.assertEqual(caught.exception.kind, kind)
        with self.assertRaises(MergeError) as caught:
            merge.interpret(1, '', 'Error: connect ECONNRESET')
        self.assertEqual(caught.exception.kind, 'rate_limit')

    def test_a_merge_runs_claude_over_a_synthetic_session_it_then_deletes(self):
        """A merge's claude -p gets v1's session and instruction, the harness's env but never the agent's MV2_*
        identity or a scrubbed name, and leaves no session behind (baa41ec, 632aebf)."""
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
        builder = config.Builder(model='sonnet', effort='low', options={'claude_max_retries': 2})
        with patch.dict(os.environ, {'MV2_AGENT_ID': 'leak', 'CLAUDECODE': '1'}):
            result = source.merge(turn, list(turn.leaves), builder)
        self.assertEqual(result, merge.Merge(0, 2, 'I handled two steps.'))
        call = self.calls()[-1]
        argv = call['argv']
        self.assertEqual(argv[argv.index('--model') + 1], 'sonnet')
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
        # The first step: v1's title row, the turn's own rows verbatim but its thinking, then the context switch.
        self.assertEqual(call['first'], 'First task')
        self.assertEqual(call['kinds'], ['custom-title', 'user', 'assistant', 'assistant', 'user', 'assistant',
                                         'user', 'assistant'])
        self.assertFalse(call['thinking'])
        self.assertIn('Current frontier (3 entries):\n\n  [0] asst_text | "I will look"\n'
                      '  [1] tool_exchange | "Bash(ls) -> a.txt b.txt"\n  [2] asst_text | "done"', call['instruction'])
        self.assertNotIn('thinking', call['instruction'])
        # Nothing of the call stays to outlive the agent: not its folder, nor Claude's project folder for it.
        runs = Path(os.environ['HOME']) / '.multiverse' / 'runs' / 'compaction'
        self.assertEqual(list(runs.iterdir()), [])
        self.assertEqual([d.name for d in (self.config / 'projects').iterdir() if 'runs-compaction' in d.name], [])
        later = [Node(0, turn.leaves[:2], 'I looked.', 3), *turn.leaves[2:]]
        source.merge(turn, later, builder)
        call = self.calls()[-1]
        # Later steps: the prompt, one assistant row per frontier entry (thinking verbatim), the context switch.
        self.assertEqual(call['kinds'], ['custom-title', 'user', 'assistant', 'assistant', 'user', 'assistant'])
        self.assertEqual(call['assistant'][:2], ['**Compacted summary (2 entries):**\n\nI looked.', 'done'])
        self.assertFalse(call['thinking'])
        self.assertIn('[0] summary node (covers 2 leaves) | "I looked."\n  [1] asst_text | "done"', call['instruction'])

    def test_merges_work_where_claude_keeps_the_project_name_whole_however_deep_the_agent(self):
        """Claude cuts a project-folder name over 200 characters to its first 200 plus a hash, so a merge working in
        a deep agent's own folder finds no session and every tree build fails (a 203-character path did)."""
        from multiverse.plugins import api
        deep = self.work / ('a-project-folder-nested-deep/' * 6) / '.multiverse'
        agent = deep / 'state' / 'agents' / self.agent_dir.name
        write(agent / 'properties.json', read(self.agent_dir / 'properties.json'))
        self.assertGreater(len(project_key(str(agent / 'compaction' / 'work'))), 200)  # where merges used to run
        session = api.SessionInfo(deep, self.agent_dir.name, 'claude', 'claude', self.session_id, workspace=str(self.work))
        work = ClaudeCompaction(self.source().harness_info, session).work_directory()
        self.assertEqual(work, (Path(os.environ['HOME']) / '.multiverse/runs/compaction' / self.agent_dir.name).resolve())
        self.assertLessEqual(len(project_key(str(work))), 200)

    def test_the_first_steps_session_carries_no_recorded_usage(self):
        """cfe3fe4: Claude Code sizes a resumed session from the last usage it finds, so a turn of a session near its
        context limit was refused as "Prompt is too long" before any request, however small the turn."""
        r, _ = conversation()
        rows = [row for row in r.rows[:12]]
        for row in rows:
            if row['type'] == 'assistant':
                row['message']['usage'] = {'input_tokens': 900, 'cache_read_input_tokens': 970000, 'output_tokens': 5}
        self.write_transcript(rows)
        source = self.source()
        turn = source.turns()[0]
        session = merge.session_from_rows(turn, source.rows_by_uuid, source.order, 's' * 36, '/tmp')
        responses = [row for row in session if row.get('type') == 'assistant']
        self.assertTrue(responses)
        self.assertEqual([row['message']['usage'] for row in responses], [{}] * len(responses))
        # The transcript's own rows are untouched.
        self.assertTrue(all(row['message']['usage']['cache_read_input_tokens'] == 970000
                            for row in source.rows_by_uuid.values() if row.get('type') == 'assistant'))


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

    def test_a_launch_carries_compaction_only_while_it_is_on_and_otherwise_clears_its_old_item(self):
        """On, a launch carries the guard, MV2_COMPACTION and the plugin's Claude directory; off for this launch (opted
        out, not converted) none of them and no stale status item an earlier launch left (63cb144)."""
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
        self.assertNotIn('MV2_COMPACTION', launch().environment)
        self.assertFalse(item.exists())

    def test_unusable_or_unconverted_settings_never_stop_a_launch_and_never_bring_the_guard(self):
        """The launch runs without compaction (no guard, so Claude compacts on its own) and its note and mv2 doctor say
        why; a guard here would block every /compact, and silence would hide that compaction is off."""
        from multiverse.plugins import config as plugins_config
        from multiverse.tools import doctor
        cases = [({'builder': {'model': 'sonnet'}}, 'belong to one harness'),
                 ({'harnesses': {'claude': {'enabled': True, 'builder': {'effort': 'extreme'}}}},
                  'harnesses.claude.builder: effort'),
                 ({'harnesses': {'claude': {'enabled': True, 'builder': {'colour': 'red'}}}}, 'colour'),
                 (None, 'compaction.json has not been converted: run mv2 plugins migrate')]
        for value, detail in cases:
            with self.subTest(detail=detail):
                if value is None:  # never the defaults in place of a compaction.json mv2 has not converted yet
                    (self.root / 'plugin-settings' / 'compaction.json').unlink()
                    write(self.root / 'compaction.json', {'harnesses': {'claude': {'enabled': True}}})
                    plugins_config.set_enabled(self.root, 'compaction', True)
                else:
                    configure(self.root, value)
                command = self.adapter.spawn(LaunchContext('spawn', self.values()))
                self.assertNotIn('hooks', self.settings(command))
                self.assertNotIn('MV2_COMPACTION', command.environment)
                # The plugin's own entry in the launch record says why (never the harness's native_mode).
                entry = command.plugins['plugins']['compaction']
                self.assertIn(detail, entry.get('problem') or entry.get('reason'))
                self.assertTrue(any(problem.startswith('Plugin compaction: ') and detail in problem
                                    for problem in doctor.run(self.root)['problems']))
        # Not converted: the plugin itself takes part and says so in the launch and its capability.
        self.assertEqual((entry['state'], entry['added']), ('loaded', ['claude_plugin_dirs']))
        self.assertTrue(entry['problem'].startswith('Launched without compaction: '))
        self.assertEqual(entry.get('mode', 'without compaction'), 'without compaction')  # recorded from item 8
        capability = compaction_capability(self.session())
        self.assertEqual(capability.state, 'error')
        self.assertIn(detail, capability.reason)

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
        # The whole chain: mv2's helper runner, then this plugin's guard, which refuses (no tree compaction installed).
        plugins_config.set_enabled(self.root, 'compaction', True)
        source = str(Path(multiverse.__file__).resolve().parents[1])
        result = subprocess.run(['sh', '-c', guard], input='{}', text=True, capture_output=True,
                                env={**os.environ, **plugin_path(), 'PYTHONPATH': source, 'MV2_PYTHON': sys.executable,
                                     'MV2_UNIVERSE': str(self.root)})
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn('blocked', result.stderr)  # the guard's refusal, not a usage error's exit 2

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
        self.assertIn('does not support compaction: tree compaction works only for Claude agents', str(caught.exception))

    @unittest.skipUnless(hasattr(__import__('multiverse.plugins.api', fromlist=['api']), 'AccessDenied'),
                         'a plugin that is off is denied its agents from plugin API 1.13')
    def test_compaction_can_be_set_up_where_it_is_off(self):
        """Where compaction is off it may not read agents (plugin API 1.13), yet its settings screen opens there to
        set it up first: a denial must never fail the screen or its save, nor read as a harness without compaction."""
        from multiverse.plugins import config as plugins_config
        command = compaction('command')
        plugins_config.set_enabled(self.root, 'compaction', False)
        view = command.overview(self.root)
        self.assertEqual([row['name'] for row in view['harnesses'] if row['supported']], ['claude'])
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
        self.assertEqual(agent.source.transcript_path(), path)


    def test_merges_run_under_the_claude_config_the_agents_launches_use(self):
        """A merge must find its session and run under the agent's own login whoever starts the build: the caller's
        CLAUDE_CONFIG_DIR, or an explicit value dropped because it looks like the default, picks another config."""
        r = Rows()
        r.user('Task', 'p0')
        for step in range(3):
            r.assistant(f'm{step}', {'type': 'text', 'text': f'step {step}'}, 5)
        self.write_transcript(r.rows)
        agent = compaction('support').open_agent(self.root, self.agent_dir.name)
        turn = agent.source.turns()[-1]
        shell = self.work / 'shell-claude'
        shell.mkdir()
        with patch.dict(os.environ, {'CLAUDE_CONFIG_DIR': str(shell)}):  # a shell with another config
            merge = agent.source.merge(turn, list(turn.leaves), agent.settings.builder)
        self.assertEqual((merge.start, merge.end), (0, 2))
        merging = compaction('sources.claude.merge')
        default = str(Path(os.path.expanduser('~')) / '.claude')
        with patch.dict(os.environ, {'CLAUDE_CONFIG_DIR': str(shell)}):
            for storage, expected in (({'CLAUDE_CONFIG_DIR': default}, default),  # explicit, though default-looking
                                      ({'CLAUDE_CONFIG_DIR': None}, None),  # the launch had it unset
                                      (None, str(shell))):  # inside the agent: its own environment
                with self.subTest(storage=storage):
                    self.assertEqual(merging.environment(3, storage=storage).get('CLAUDE_CONFIG_DIR'), expected)
        properties = read(self.agent_dir / 'properties.json')
        del properties['native_storage_environment']  # launched before mv2 recorded it
        write(self.agent_dir / 'properties.json', properties)
        source = compaction('support').open_agent(self.root, self.agent_dir.name).source
        with patch.dict(os.environ, {'MV2_AGENT_DIR': str(self.agent_dir)}):
            self.assertIsNone(source.merge_storage())  # its own session: what it inherited is its launch's
        with patch.dict(os.environ, {'MV2_AGENT_DIR': str(self.agent_dir), 'CLAUDE_CONFIG_DIR': 'relative-config'}):
            # set relative to the launch directory, not the merge's own: resolved against the agent's workspace
            self.assertEqual(source.merge_storage(),
                             {'CLAUDE_CONFIG_DIR': os.path.normpath(os.path.join(str(self.work), 'relative-config'))})
        with self.assertRaises(compaction('engine.protocol').MergeError) as caught:
            source.merge_storage()  # a shell or the dashboard: no way to tell
        self.assertIn('no record of the Claude config', str(caught.exception))
        before = set(self.config.rglob('*.jsonl'))
        legacy = source.turns()[-1]
        with self.assertRaises(compaction('engine.protocol').MergeError):  # and the refusal writes nothing first
            source.merge(legacy, list(legacy.leaves), agent.settings.builder)
        self.assertEqual(set(self.config.rglob('*.jsonl')) - before, set())


    def test_a_merge_finds_the_agents_store_whatever_home_and_directory_the_builder_runs_in(self):
        """Unset or empty CLAUDE_CONFIG_DIR means the launch HOME's .claude, and a relative one the launch directory's:
        replayed without that context, a builder elsewhere silently picks another store and login."""
        from multiverse.harnesses.claude import claude_home
        merging = compaction('sources.claude.merge')
        workspace, original, builder = self.work / 'launch-workspace', self.work / 'agent-user', self.work / 'builder-user'
        workspace.mkdir()
        for config in (None, '', 'relative-config'):
            with self.subTest(config=config):
                expected = (workspace / config) if config else (original / '.claude')
                properties = read(self.agent_dir / 'properties.json')
                write(self.agent_dir / 'properties.json', {  # as a launch records it, its HOME included
                    **properties, 'workspace': str(workspace), 'native_session_home': str(expected),
                    'native_storage_environment': {'CLAUDE_CONFIG_DIR': config, 'HOME': str(original)}})
                source = compaction('support').open_agent(self.root, self.agent_dir.name).source
                with patch.dict(os.environ, {'HOME': str(builder), 'CLAUDE_CONFIG_DIR': str(self.work / 'caller')}):
                    env = merging.environment(3, storage=source.merge_storage())
                    store = claude_home(env)
                    store = store if store.is_absolute() else source.work_directory() / store  # the merge's own cwd
                self.assertEqual(os.path.normpath(store), os.path.normpath(expected))
                self.assertEqual(source.claude_home(), expected)  # where the merge writes its session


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

    def tasks(self, count=4):
        r = Rows()
        for index in range(count):
            r.user(f'Task {index}', f'p{index}')
            for step in range(3):
                r.assistant(f'm{index}-{step}', {'type': 'text', 'text': f'step {step} of task {index}'}, 5)
        return r

    def install(self, offered):
        events = []
        code = entry.install(str(self.agent_dir), {'trigger': 'manual', 'offered': offered}, events.append)
        return code, events

    def guard(self):
        """The guard as Claude runs it for this session's /compact (PreCompact's input)."""
        event = {'session_id': self.session_id, 'trigger': 'manual', 'hook_event_name': 'PreCompact'}
        with patch.dict(os.environ, {'MV2_AGENT_DIR': str(self.agent_dir)}):
            return entry.guard(json.dumps(event))

    def test_a_transcript_missing_part_of_the_session_hands_that_compaction_to_claude(self):
        """Installing from a transcript with a gap replaces the live conversation with its tail: data loss."""
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        r = self.tasks()
        live = [{'handle': row['uuid'], 'role': row['type']} for row in r.rows]
        for stored, why in (
                ([row for index, row in enumerate(r.rows) if index != 5], 'a row in task 1 was never stored'),
                (r.rows[:-4], 'the last turn was never stored'),  # the chain is whole; the live session says more
        ):
            with self.subTest(why):
                self.write_transcript(stored)
                code, events = self.install(live)
                self.assertEqual(code, 0, events)
                self.assertEqual([event['event'] for event in events if event['event'] in ('message', 'result')], [])
                handed = [event for event in events if event['event'] == 'unavailable']
                self.assertEqual(len(handed), 1, events)
                self.assertIn('transcript', handed[0]['message'])
                # Claude's own compaction may run this once: the guard lets it through, then refuses again.
                self.assertEqual(self.guard(), 0)
                self.assertEqual(self.guard(), 2)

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
        """Claude's compaction is how a broken transcript recovers; misreading it would hand over every time."""
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        r = self.tasks(3)
        kept = r.rows[-4:]  # Claude keeps the last turn verbatim
        stored = [row for index, row in enumerate(r.rows) if index != 2]  # the gap, in task 0
        summary_id = str(uuid4())
        boundary = r.add('system', subtype='compact_boundary', chained=False, logicalParentUuid=r.parent,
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
        turns = source.turns()
        self.assertEqual([turn.prompt.content['text'] for turn in turns],
                         ['This session is being continued: tasks 0 to 2.', 'Task 2', 'Task 3'])
        code, events = self.install([{'handle': row['uuid'], 'role': row['type']} for row in live])
        self.assertEqual(code, 0, events)
        self.assertEqual(events[-1]['event'], 'result', events)
        self.assertNotIn(boundary['uuid'], [event.get('message', {}).get('keep') for event in events])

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
        with self.subTest('a hand-over whose allowance cannot be written'):
            self.write_transcript([row for index, row in enumerate(r.rows) if index != 2])
            (folder / 'hand-over.json').mkdir()  # the allowance cannot be stored there
            code, events = self.install(live)
            self.assertEqual(code, 1)
            self.assertEqual([event['event'] for event in events if event['event'] in ('unavailable', 'failed')],
                             ['failed'], events)
            self.assertIn("could not be handed to the harness's own compaction", events[-1]['message'])
            self.assertNotIn('unexpected error', events[-1]['message'])
            self.assertEqual(self.guard(), 2)  # nothing was handed over, so Claude's own compaction is refused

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

    def test_a_hand_over_lets_through_only_that_sessions_compaction_and_only_soon(self):
        """The guard's allowance must not outlive the compaction it was made for: any Claude compaction it lets
        through while tree compaction is on is the summary the person chose against."""
        configure(self.root, {'harnesses': {'claude': {'enabled': True}}})
        r = self.tasks(2)
        live = [{'handle': row['uuid'], 'role': row['type']} for row in r.rows]
        self.write_transcript([row for index, row in enumerate(r.rows) if index != 2])

        def guard(event):
            with patch.dict(os.environ, {'MV2_AGENT_DIR': str(self.agent_dir)}):
                return entry.guard(json.dumps(event))

        mine = {'session_id': self.session_id, 'trigger': 'manual', 'hook_event_name': 'PreCompact'}
        self.assertEqual(self.install(live)[1][-1]['event'], 'unavailable')
        self.assertEqual(guard({**mine, 'session_id': str(uuid4())}), 2)  # another session's compaction
        self.assertEqual(guard({**mine, 'trigger': 'auto'}), 2)  # another compaction of this session
        for event in ({}, {'trigger': 'manual'}, {'session_id': self.session_id},
                      {**mine, 'trigger': 'sometimes'}):  # input that names no compaction must not use it up
            with self.subTest(event=event):
                self.assertEqual(guard(event), 2)
        self.assertEqual(guard(mine), 0)
        self.assertEqual(guard(mine), 2)  # used up
        self.assertEqual(self.install(live)[1][-1]['event'], 'unavailable')
        with patch.object(Store, 'HAND_OVER_SECONDS', -1):
            self.assertEqual(guard(mine), 2)  # too late: some other compaction

    def test_a_pane_running_another_claude_session_hands_its_compaction_to_claude(self):
        """After an in-pane /resume the live session isn't the one mv2 recorded: a hand-over naming mv2's session
        makes the guard refuse the very compaction the notice promised Claude would do, so nothing compacts."""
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
                self.assertEqual(code, 0, events)
                handed = [event for event in events if event['event'] == 'unavailable']
                self.assertEqual(len(handed), 1, events)
                self.assertIn(resumed[:8], handed[0]['message'])
                event = {'session_id': resumed, 'trigger': trigger, 'hook_event_name': 'PreCompact'}
                with patch.dict(os.environ, {'MV2_AGENT_DIR': str(self.agent_dir)}):
                    self.assertEqual(entry.guard(json.dumps(event)), 0)  # the session Claude compacts is let through

    def test_claudes_own_compaction_after_a_hand_over_clears_compact_failed(self):
        """After a hand-over Claude's compaction succeeded, yet "/compact failed" stayed on the status line until the
        next tree compaction: the line said the agent could not compact when it just had."""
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


if __name__ == '__main__':
    unittest.main()
