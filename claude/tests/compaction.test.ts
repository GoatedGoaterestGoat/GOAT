// Offline tests of the compaction plugin's Claude hooks:
// `claude plugin test src/multiverse/plugins/builtin/compaction/claude`.
// The test's hooks stand in for Claude's core (its own compaction beneath this
// plugin) and the host: the install process it spawns, the background builder
// it runs, and the status line, notices and toasts it shows.
import type { On, SessionMessage } from 'claude-code'
import { describe, expect, mock, test } from 'claude-code/testing'
import { oneOff, parseStatus, refused, registerCompaction, stopped } from '../hooks/compaction'

type Spawned = { argv: readonly string[]; input?: string; env?: Record<string, string> }

type Options = { enabled?: boolean; exit?: number | null; statuses?: object[]; stderr?: string; off?: boolean;
                 env?: Record<string, string>; stuck?: boolean; guard?: number }

// `statuses` answer the status and background runs in turn, the last one repeating; `guard` is the guard's exit code.
function world(on: On, events: object[], options: Options = {}) {
  mock.env(on, { MV2_PYTHON: '/python', MV2_AGENT_DIR: '/agent', ...(options.enabled === false ? {} : { MV2_COMPACTION: '1' }),
                 ...options.env })
  const clock = mock.clock(on)
  const spawned: Spawned[] = []
  on('process.spawn', async function* ($, e) {
    spawned.push({ argv: e.argv, input: e.input, env: e.env })
    for (const event of events) yield { stream: 'stdout' as const, text: JSON.stringify(event) + '\n' }
    if (options.stderr) yield { stream: 'stderr' as const, text: options.stderr }
    return { value: { code: options.exit === undefined ? 0 : options.exit, signal: null } }
  })
  const runs: (readonly string[])[] = [], runEnvs: (Record<string, string> | undefined)[] = []
  const reports = [...(options.statuses ?? [{ enabled: true, trees: 0, missing: 0, building: false, failed: 0 }])]
  on('process.run', async ($, e) => {
    runs.push(e.argv)
    runEnvs.push(e.init?.env)
    if (options.stuck && (e.argv[5] === 'background' || e.argv[5] === 'guard')) {  // as when the engine aborts a run past its timeoutMs
      throw new Error(`$.process.run(${e.argv[0]}) aborted: still running after ${e.init?.timeoutMs}ms`)
    }
    if (options.off) {  // mv2 refuses the plugin's helper: the plugin is off here now
      const stderr = `mv2 plugin compaction ${e.argv[5]}: compaction is off here\n`
      return { value: { exitCode: 1, stdout: '', stderr, isStdoutTruncated: false, isStderrTruncated: false } }
    }
    const asked = e.argv[5] === 'status' || e.argv[5] === 'background'
    const status = asked ? (reports.length > 1 ? reports.shift() : reports[0]) : undefined
    const stdout = status ? JSON.stringify({ event: 'status', ...status }) + '\n' : ''
    const exitCode = e.argv[5] === 'guard' ? options.guard ?? 0 : 0
    return { value: { exitCode, stdout, stderr: '', isStdoutTruncated: false, isStderrTruncated: false } }
  })
  // The status-line item file, as the plugin's Python writes it.
  const writes: { path: string; text: string }[] = []
  on('fs.exists', async ($, e) => ({ value: e.path === '/agent/status-items/compaction.txt' }))
  on('fs.write', async ($, e) => { writes.push({ path: e.path, text: e.text }); return { value: undefined } })
  // Claude's own compaction, beneath the mod.
  const core: string[] = []
  on('session.compact', async ($, e) => {
    core.push(e.trigger)
    return { messages: [{ role: 'user', text: 'Claude summary', toolUses: [] }] }
  })
  on('classic.PreCompact', async () => ({ block: "the launch's guard" }))  // beneath this plugin, as Claude runs it
  on('session.id', async () => ({ value: 'live-session' }))
  on('classic.Stop', async () => ({}))
  on('classic.SessionStart', async () => ({}))
  on('session.start', async ($, e) => ({ cwd: e.cwd }))
  const statuses: (string | undefined)[] = [], logs: string[] = [], toasts: string[] = []
  on('ui.status', async ($, e) => { statuses.push(e.text); return { value: undefined } })
  on('ui.log', async ($, e) => { logs.push(e.text); return { value: undefined } })
  on('ui.toast', async ($, e) => { toasts.push(e.text); return { value: undefined } })
  return { clock, spawned, runs, runEnvs, core, statuses, logs, toasts, writes }
}

const offered: SessionMessage[] = [
  { role: 'user', text: 'Fix the bug', toolUses: [], handle: 'row-1' },
  { role: 'assistant', text: 'Fixed.', toolUses: [], handle: 'row-2' },
]

const built = { role: 'assistant', text: 'I traced the bug to parse().', toolUses: [] }

const success = [
  { event: 'progress', phase: 'building', turn: 'turn-aaaaaaaa', turns: 2, turns_done: 0, merges: 1, merges_left: 3 },
  { event: 'error', turn: 'turn-aaaaaaaa', kind: 'rate_limit', message: 'HTTP 429', retrying: true, attempt: 1, attempts: 10, wait: 20 },
  { event: 'progress', phase: 'built', turns: 2, turns_done: 2 },
  { event: 'message', message: { keep: 'row-1' } },
  { event: 'message', message: built },
  { event: 'result', count: 2, install_id: 'install-1', path: '/agent/compaction/installs/install-1.json',
    stats: { turns: 3, summarized: 1, tokens_before: 9000, tokens_after: 1200 } },
]

describe('session.compact', () => {
  test('answers /compact with the conversation the install streamed, showing its progress and errors', async ($, on) => {
    const w = world(on, success)
    const result = await $.session.compact({ trigger: 'manual', messages: offered })
    expect(result).toEqual({ messages: [offered[0], built] })
    expect(w.core).toEqual([])
    expect(w.spawned[0]!.argv).toEqual(['/python', '-m', 'multiverse.plugins', 'run', 'compaction', 'install', '--agent-dir', '/agent'])
    const request = JSON.parse(w.spawned[0]!.input ?? '{}')
    expect(request.trigger).toBe('manual')
    expect(request.offered).toEqual([{ handle: 'row-1', role: 'user' }, { handle: 'row-2', role: 'assistant' }])
    expect(request.session).toBe('live-session')  // the session Claude runs, which the guard will see
    expect(w.statuses).toContain('compacting ▱▱▱▱▱▱▱▱ 0/2 turns · turn turn-aaa: 1 merges, 3 to go')
    expect(w.statuses).toContain('compacting · rate_limit on turn turn-aaa, retrying in 20s')
    expect(w.statuses.at(-1)).toBeUndefined()
    expect(w.logs).toContain('mv2 compaction: turn turn-aaa: rate_limit: HTTP 429 (retry 1/10 in 20s)')
    expect(w.toasts.length).toBe(1)
    expect(w.logs.at(-1)).toBe('mv2 compaction: 3 turns, 1 summarized, about 9000 → 1200 tokens')
  })

  test('a span summary\'s progress and errors are named in words, never as a turn', async ($, on) => {
    // qa-compaction: the notice read "turn summary:: cannot_run ..." (the summary's ID cut as if a turn's)
    const where = 'summary of turns 1-20'
    const w = world(on, [
      { event: 'progress', phase: 'summarizing', summary: '2-1-20', where },
      { event: 'error', turn: 'summary:2-1-20', where, kind: 'rate_limit', message: 'HTTP 429', retrying: true, attempt: 1, attempts: 10, wait: 20 },
      { event: 'error', turn: 'summary:2-1-20', where, kind: 'cannot_run', message: 'invalid_request', retrying: false },
      { event: 'failed', message: 'Could not build the summary of turns 1-20: cannot_run: invalid_request' },
    ], { exit: 1 })
    await $.session.compact({ trigger: 'manual', messages: offered })
    expect(w.statuses).toContain('compacting · writing the summary of turns 1-20')
    expect(w.statuses).toContain('compacting · rate_limit on summary of turns 1-20, retrying in 20s')
    expect(w.logs).toContain('mv2 compaction: summary of turns 1-20: cannot_run: invalid_request')
    expect(w.logs.join('\n')).not.toContain('turn summary')
  })

  test('a refused turn shows two notices, its first refusal and the outcome, never one per try', async ($, on) => {
    // The user (2026-12-06): every try showed Claude Code's raw API text ("Try rephrasing the request...").
    const refused = { turn: 'turn-aaaaaaaa', kind: 'refused', message: 'API Error: flagged', attempts: 3 }
    const first = "Sonnet 5.5's safeguards flagged the summary of turn 2 of 2. Trying again (up to 3 times)."
    const outcome = 'Turn 2: still flagged after 3 more tries; the backup model claude-sonnet-4-6 takes over ' +
      '(setting: harnesses.claude.builder.fallback_model).'
    const w = world(on, [
      { event: 'error', ...refused, retrying: true, attempt: 1 },
      { event: 'notice', message: first },
      { event: 'error', ...refused, retrying: true, attempt: 2 },
      { event: 'error', ...refused, retrying: false, attempt: 4 },
      { event: 'notice', message: outcome },
      ...success.slice(1),
    ])
    await $.session.compact({ trigger: 'manual', messages: offered })
    expect(w.toasts.slice(0, 3)).toEqual([`mv2 compaction: ${first}`, `mv2 compaction: ${outcome}`,
      'mv2 compaction: turn turn-aaa: rate_limit: HTTP 429 (retry 1/10 in 20s)'])  // other errors still show
    // qa-compaction: each try was a notice in the conversation too (seven lines); build.log keeps them
    expect(w.logs.filter((line) => line.includes('flagged'))).toEqual([`mv2 compaction: ${first}`, `mv2 compaction: ${outcome}`])
  })

  test('a failed install skips with its reason and never falls back to Claude', async ($, on) => {
    const w = world(on, [{ event: 'failed', message: 'Could not build 1 summary tree(s): turn abc: refused' }], { exit: 1 })
    const result = await $.session.compact({ trigger: 'manual', messages: offered })
    expect(result).toEqual({ skip: 'mv2 compaction: Could not build 1 summary tree(s): turn abc: refused' })
    expect(w.core).toEqual([])
    expect(w.toasts.at(-1)).toBe('mv2 compaction: Could not build 1 summary tree(s): turn abc: refused')
  })

  test('an automatic compaction failing the same way again within 10 minutes is not announced again', async ($, on) => {
    // qa-compaction: Claude retried a failing automatic compaction eight times in one long turn, eight notices.
    const reason = "mv2 compaction: harnesses.claude.builder: model 'sonnet': not allowed"
    const w = world(on, [{ event: 'failed', message: reason }], { exit: 1 })
    const announced = () => w.logs.filter((line) => line === reason).length
    for (let attempt = 0; attempt < 3; attempt++) {
      expect(await $.session.compact({ trigger: 'auto', messages: offered })).toEqual({ skip: reason })
    }
    expect(announced()).toBe(1)
    await $.session.compact({ trigger: 'manual', messages: offered })  // a typed /compact is always answered
    expect(announced()).toBe(2)
    await w.clock.advance(10 * 60 * 1000)
    await $.session.compact({ trigger: 'auto', messages: offered })
    expect(announced()).toBe(3)
  })

  test('an install that is unavailable (settings not converted yet) hands this compaction to Claude', async ($, on) => {
    const reason = 'compaction.json has not been converted: run mv2 plugins migrate'
    const w = world(on, [{ event: 'unavailable', message: reason }])
    const result = await $.session.compact({ trigger: 'manual', messages: offered })
    expect(result).toEqual({ messages: [{ role: 'user', text: 'Claude summary', toolUses: [] }] })
    expect(w.core).toEqual(['manual'])
    expect(w.logs).toContain(`mv2 compaction: ${reason}; Claude compacts this time`)
    expect(w.toasts).toEqual([])
  })

  test('a failure only the hook sees is a failed /compact on the status line, for its own attempt', async ($, on) => {
    // mv2-lead-II: a hook out of time toasted the failure, but its stopped helper recorded a cancel, so the status
    // line never said "/compact failed". Every failure the hook answers records it, for that attempt only.
    const crashed = world(on, [], { exit: 3, stderr: 'Traceback: something broke' })
    const result = await $.session.compact({ trigger: 'manual', messages: offered })
    expect(result).toEqual({ skip: 'mv2 compaction: the compaction process stopped (exit 3): Traceback: something broke' })
    await crashed.clock.settle()
    const attempt = JSON.parse(crashed.spawned[0]?.input ?? '{}').attempt
    expect(typeof attempt).toBe('number')
    expect(statusRuns(crashed.runs).map((run) => run.slice(6))).toEqual(
      [['--agent-dir', '/agent', '--compact-failed', String(attempt)]])
  })

  test('a helper that says it was cancelled is a neutral stop, never a failed /compact', async ($, on) => {
    // The reviewer: install streamed "failed: cancelled" when it handled its stop, and the hook took that for a
    // failure and marked "/compact failed".
    const w = world(on, [{ event: 'cancelled' }], { exit: 1 })
    const result = await $.session.compact({ trigger: 'manual', messages: offered })
    expect(result).toEqual({ skip: 'mv2 compaction: stopped before it finished (interrupted, or another hook answered first)' })
    expect(w.toasts).toEqual([])
    await w.clock.settle()
    expect(statusRuns(w.runs).map((run) => run.slice(6))).toEqual([['--agent-dir', '/agent']])
  })

  test('each attempt has a newer number than the last, and a compaction that worked marks nothing', async ($, on) => {
    const w = world(on, success)
    await $.session.compact({ trigger: 'manual', messages: offered })
    await $.session.compact({ trigger: 'manual', messages: offered })
    const [first, second] = w.spawned.map((spawned) => JSON.parse(spawned.input ?? '{}').attempt)
    expect(second).toBeGreaterThan(first)
    await w.clock.settle()
    expect(statusRuns(w.runs).map((run) => run.slice(6))).toEqual([['--agent-dir', '/agent'], ['--agent-dir', '/agent']])
  })

  test('Claude\'s own compaction once tree compaction is off clears "/compact failed"', async ($, on) => {
    const w = world(on, [{ event: 'unavailable', message: 'compaction is off for the claude harness in this universe' }])
    await $.session.compact({ trigger: 'manual', messages: offered })
    expect(w.core).toEqual(['manual'])
    await w.clock.settle()
    const attempt = JSON.parse(w.spawned[0]?.input ?? '{}').attempt  // its own attempt (the reviewer: a bare clear
    expect(w.runs.filter((run) => run[5] === 'status')).toEqual(     // could undo a newer failure)
      [['/python', '-m', 'multiverse.plugins', 'run', 'compaction', 'status', '--agent-dir', '/agent', '--compacted',
        String(attempt)]])
  })

  test('the plugin turned off while the agent runs: this /compact is Claude\'s, at once and with one notice', async ($, on) => {
    // mv2 refuses the plugin's install (exit 1, nothing on stdout): tree compaction is off for this session.
    const w = world(on, [], { exit: 1, stderr: 'mv2 plugin compaction install: compaction is off here\n' })
    const result = await $.session.compact({ trigger: 'manual', messages: offered })
    expect(result).toEqual({ messages: [{ role: 'user', text: 'Claude summary', toolUses: [] }] })
    expect(w.core).toEqual(['manual'])
    expect(w.logs).toContain('mv2 compaction: tree compaction is not on here (mv2 plugin compaction install: ' +
      'compaction is off here); Claude compacts this time')
    expect(w.toasts).toEqual([])
    expect(w.writes).toContainEqual({ path: '/agent/status-items/compaction.txt', text: '' })
  })

  test('the harness turned off while the agent runs: the install says so and Claude compacts', async ($, on) => {
    const reason = 'compaction is off for the claude harness in this universe'
    const w = world(on, [{ event: 'unavailable', message: reason }])
    const result = await $.session.compact({ trigger: 'manual', messages: offered })
    expect(w.core).toEqual(['manual'])
    expect(result).toEqual({ messages: [{ role: 'user', text: 'Claude summary', toolUses: [] }] })
    expect(w.logs).toContain(`mv2 compaction: ${reason}; Claude compacts this time`)
  })

  test('mv2 refusing a helper is told from a helper that ran, stopped or timed out', () => {
    expect(refused(1, '')).toBe(true)
    expect(refused(1, '{"event":"failed"}\n')).toBe(false)
    expect(refused(0, '')).toBe(false)
    expect(refused(null, '')).toBe(false)
    expect(refused(2, '')).toBe(false)
  })

  const broken: [string, object[], number | null, string][] = [
    ['a stopped process', [], null, 'the compaction process stopped'],
    ['a short stream', [{ event: 'message', message: built }, { event: 'result', count: 2, install_id: 'i' }], 0,
      'expected 2 messages'],
    ['an unknown row', [{ event: 'message', message: { keep: 'row-9' } }, { event: 'result', count: 1, install_id: 'i' }],
      0, 'did not offer (row-9)'],
  ]
  for (const [name, events, exit, reason] of broken) {
    test(`${name} skips with its reason`, async ($, on) => {
      const w = world(on, events, { exit })
      const result = await $.session.compact({ trigger: 'manual', messages: offered })
      expect(result.skip?.includes(reason)).toBe(true)
      expect(w.core).toEqual([])
    })
  }

  test("leaves Claude's compaction alone when compaction is off", async ($, on) => {
    const w = world(on, success, { enabled: false })
    await $.session.compact({ trigger: 'manual', messages: offered })
    expect(w.core).toEqual(['manual'])
    expect(w.spawned).toEqual([])
  })

  test("leaves a subagent's compaction to Claude and refuses precompute", async ($, on) => {
    const w = world(on, success)
    await $.session.compact({ trigger: 'auto', messages: offered, agentId: 'sub-1' })
    expect(w.core).toEqual(['auto'])
    const precompute = await $.session.compact({ trigger: 'precompute', messages: offered })
    expect('skip' in precompute).toBe(true)
    expect(w.spawned).toEqual([])
  })
})

describe('"Summarize from here" and "Summarize up to here"', () => {
  // They run only PreCompact. Without this answer, or with one for the wrong case, Claude prints the guard's whole
  // shell command, or blocks the options (and the /compact handed to Claude) after tree compaction was turned off.
  const ours = "Tree compaction is on, so Claude's own summaries are blocked. Use /compact, or turn tree compaction " +
    'off to use this.'
  const cases: [string, { trigger?: 'manual' | 'auto'; agent_id?: string }, Options, string, number][] = [
    ['on: blocked with a sentence for the person', {}, { guard: 2 }, ours, 1],
    ['turned off since the launch, as for a /compact handed to Claude', {}, { guard: 0 }, "the launch's guard", 1],
    ['the plugin turned off, so mv2 refuses the guard', {}, { off: true }, "the launch's guard", 1],
    ['no answer from the guard in time', {}, { guard: 2, stuck: true }, "the launch's guard", 1],
    ["a subagent's own compaction", { agent_id: 'sub-1' }, { guard: 2 }, "the launch's guard", 0],
    ['an automatic compaction', { trigger: 'auto' }, { guard: 2 }, "the launch's guard", 0],
    ['off at launch', {}, { guard: 2, enabled: false }, "the launch's guard", 0],
  ]
  for (const [name, input, options, block, asked] of cases) {
    test(name, async ($, on) => {
      const w = world(on, [], options)
      const result = await $.classic.PreCompact({ trigger: 'manual', custom_instructions: null, ...input })
      expect(result.block).toBe(block)
      expect(w.runs).toEqual(asked ? [['/python', '-m', 'multiverse.plugins', 'run', 'compaction', 'guard']] : [])
    })
  }
})

describe('turn end', () => {
  test('starts the background builder with when the turn ended', async ($, on) => {
    const w = world(on, [])
    await $.classic.Stop({ stop_hook_active: false })
    await w.clock.settle()
    const argv = w.runs.find((run) => run.includes('background'))
    expect(argv?.slice(0, 8)).toEqual(['/python', '-m', 'multiverse.plugins', 'run', 'compaction', 'background', '--agent-dir', '/agent'])
    expect(argv?.[8]).toBe('--turn-ended')
    expect(Number(argv?.[9])).toBe(w.clock.now())
  })

  test('does nothing when compaction is off', async ($, on) => {
    const w = world(on, [], { enabled: false })
    await $.classic.Stop({ stop_hook_active: false })
    await w.clock.settle()
    expect(w.runs.filter((run) => run.includes('background'))).toEqual([])
  })

  test('the plugin turned off while the agent runs: turn ends say nothing and the status line drops the item', async ($, on) => {
    const w = world(on, [], { off: true })
    await $.classic.Stop({ stop_hook_active: false })
    await $.classic.Stop({ stop_hook_active: false })
    await w.clock.settle()
    expect(w.runs.filter((run) => run[5] === 'background').length).toBe(2)
    expect(w.logs).toEqual([])
    expect(w.toasts).toEqual([])
    expect(w.writes).toContainEqual({ path: '/agent/status-items/compaction.txt', text: '' })
  })
})

const statusRuns = (runs: (readonly string[])[]) => runs.filter((run) => run[5] === 'status')

describe('one-off scheduler', () => {
  test("the summary line names the settings a /compact's arguments chose, and nothing otherwise", () => {
    expect(oneOff({ scheduler_from: 'arguments', scheduler: { scheduler: 'proportional', budget: 60000 } }))
      .toBe(' (this time: proportional, budget 60000)')
    expect(oneOff({ scheduler_from: 'arguments', scheduler: { scheduler: 'last_k_raw', budget: 0, k: 4, image_mode: 'drop_all' } }))
      .toBe(' (this time: last_k_raw, budget 0, k 4)')
    expect(oneOff({ scheduler_from: 'universe', scheduler: { scheduler: 'last_k_raw', budget: 0, k: 2 } })).toBe('')
    expect(oneOff({})).toBe('')
  })
})

describe('status line', () => {
  test('a status is the last status line a process printed', () => {
    expect(parseStatus('noise\n{"event":"status","trees":1}\n{"event":"status","trees":2}\n')).toEqual({ event: 'status', trees: 2 })
    expect(parseStatus('{"event":"log"}\nnot json\n')).toBeUndefined()
  })

  test('the session start catches up as at a turn end: every turn so far has ended', async ($, on) => {
    const w = world(on, [])
    await $.classic.SessionStart({ source: 'resume' })
    await w.clock.settle()
    expect(w.runs).toEqual([['/python', '-m', 'multiverse.plugins', 'run', 'compaction', 'background', '--agent-dir', '/agent',
                             '--turn-ended', String(w.clock.now())]])
  })

  test('a turn-end call that does not finish says what did not finish, never that a build failed', async ($, on) => {
    // The turn-end call starts the builder, then answers; the builder runs on whatever happens to the call.
    const w = world(on, [], { stuck: true })
    await $.classic.Stop({ stop_hook_active: false })
    await $.classic.SessionStart({ source: 'resume' })
    await w.clock.settle()
    const said = w.logs.filter((line) => line.includes('turn-end update did not finish'))
    expect(said.length).toBe(2)
    expect(said[0]).toContain('process.run')  // the call's own error, in parentheses
    expect(said[0]).toContain('trees still missing are built later, or by /compact')
    expect(w.logs.join('\n')).not.toContain('build failed')
  })

  test('a status read the plugin can no longer answer drops the item', async ($, on) => {
    const w = world(on, [], { off: true })
    await $.session.start({ cwd: '/work', surface: 'terminal', isInteractive: true })
    await w.clock.settle()
    expect(statusRuns(w.runs).length).toBe(1)
    expect(w.writes).toEqual([{ path: '/agent/status-items/compaction.txt', text: '' }])
    expect(w.logs).toEqual([])
  })

  test('a reload (session.start) reads the status again in an interactive session', async ($, on) => {
    const w = world(on, [])
    await $.session.start({ cwd: '/work', surface: 'terminal', isInteractive: true })
    await w.clock.settle()
    expect(statusRuns(w.runs)).toEqual([['/python', '-m', 'multiverse.plugins', 'run', 'compaction', 'status', '--agent-dir', '/agent']])
    await $.session.start({ cwd: '/work', surface: null, isInteractive: false })
    await w.clock.settle()
    expect(statusRuns(w.runs).length).toBe(1)
  })

  test('the turn end runs the builder call before the hook returns, so a reload cannot cancel it', async ($, on) => {
    const w = world(on, [])
    await $.classic.Stop({ stop_hook_active: false })
    expect(w.runs.filter((run) => run[5] === 'background').length).toBe(1)
  })

  test('nothing is read when compaction is off', async ($, on) => {
    const w = world(on, [], { enabled: false })
    await $.classic.SessionStart({ source: 'startup' })
    await $.classic.Stop({ stop_hook_active: false })
    await w.clock.advance(60000)
    expect(w.runs).toEqual([])
  })

  test('while a builder runs, the status is read every 15 s until it is done', async ($, on) => {
    const w = world(on, [], { statuses: [
      { enabled: true, trees: 1, missing: 2, building: true }, { enabled: true, trees: 2, missing: 1, building: true },
      { enabled: true, trees: 3, missing: 0, building: false }] })
    await $.classic.Stop({ stop_hook_active: false })
    await w.clock.settle()
    expect(statusRuns(w.runs).length).toBe(0)
    await w.clock.advance(15000)
    expect(statusRuns(w.runs).length).toBe(1)
    await w.clock.advance(15000)
    expect(statusRuns(w.runs).length).toBe(2)
    await w.clock.advance(60000)
    expect(statusRuns(w.runs).length).toBe(2)
  })

  test('a /compact reads the status again, and its progress shows in this plugin\'s own slot, cleared after', async ($, on) => {
    const w = world(on, success)
    await $.session.compact({ trigger: 'manual', messages: offered })
    await w.clock.settle()
    expect(statusRuns(w.runs).length).toBe(1)
    expect(w.statuses[0]).toBe('compacting…')
    expect(w.statuses.at(-1)).toBeUndefined()
  })
})

describe('the helpers run the mv2 that launched the agent', () => {
  // A run copy, worktree or non-editable install leaves the interpreter with another mv2: imported from there, the
  // helper is another version, or none at all. /compact runs install and then a status refresh; a turn end runs the
  // background builder.
  test('MV2_SOURCE goes first on PYTHONPATH for each helper call', async ($, on) => {
    const w = world(on, success, { env: { MV2_SOURCE: '/mv2/src', PYTHONPATH: '/user/lib' } })
    await $.session.compact({ trigger: 'manual', messages: offered })
    await $.classic.Stop({ stop_hook_active: false })
    await $.classic.PreCompact({ trigger: 'manual', custom_instructions: null })
    await w.clock.settle()
    expect(w.spawned[0]?.env?.PYTHONPATH).toBe('/mv2/src:/user/lib')
    expect(w.runs.map((argv) => argv[5])).toEqual(expect.arrayContaining(['status', 'background', 'guard']))
    for (const env of w.runEnvs) expect(env?.PYTHONPATH).toBe('/mv2/src:/user/lib')
  })

  // Already first is left alone (the multiverse mod's rule, so no '/mv2/src:/mv2/src'); later, or a mere prefix of the
  // first entry, still goes first.
  for (const [name, path, expected] of [
    ['already the whole PYTHONPATH', '/mv2/src', '/mv2/src'],
    ['already first', '/mv2/src:/user/lib', '/mv2/src:/user/lib'],
    ['later on PYTHONPATH', '/user/lib:/mv2/src', '/mv2/src:/user/lib:/mv2/src'],
    ['a prefix of the first entry', '/mv2/src2', '/mv2/src:/mv2/src2'],
  ] as const) {
    test(`MV2_SOURCE ${name}`, async ($, on) => {
      const w = world(on, success, { env: { MV2_SOURCE: '/mv2/src', PYTHONPATH: path } })
      await $.session.compact({ trigger: 'manual', messages: offered })
      await $.classic.Stop({ stop_hook_active: false })
      await w.clock.settle()
      expect(w.spawned[0]?.env?.PYTHONPATH).toBe(expected)
      expect(w.runEnvs.length).toBeGreaterThan(0)
      for (const env of w.runEnvs) expect(env?.PYTHONPATH).toBe(expected)
    })
  }

  test('without MV2_SOURCE the helpers keep the environment as it is', async ($, on) => {
    const w = world(on, success, { env: { PYTHONPATH: '/user/lib' } })
    await $.session.compact({ trigger: 'manual', messages: offered })
    await $.classic.Stop({ stop_hook_active: false })
    await w.clock.settle()
    expect(w.spawned[0]?.env).toBeUndefined()
    expect(w.runEnvs.length).toBeGreaterThan(0)
    for (const env of w.runEnvs) expect(env).toBeUndefined()
  })
})

describe('a compaction Claude stops', () => {
  test('is told apart only as far as Claude says why: out of its budget, or abandoned', () => {
    // qa-compaction: an Esc showed "unexpected error: ... aborted"; the reviewer: an aborted signal alone is not an
    // Esc (a hook above settling first, or the budget running out, abort it too).
    const running = new AbortController(), aborted = new AbortController()
    aborted.abort()
    const unmetered = { ms: 0, remainingMs: Infinity }
    expect(stopped({ signal: running.signal, budget: unmetered })).toBeUndefined()
    expect(stopped({ signal: undefined })).toBeUndefined()
    expect(stopped({ signal: aborted.signal, budget: unmetered })).toBe('abandoned')
    expect(stopped({ signal: aborted.signal, budget: { ms: 60000, remainingMs: 1200 } })).toBe('abandoned')
    expect(stopped({ signal: aborted.signal, budget: { ms: 60000, remainingMs: 0 } })).toBe('out of time')
  })
})

describe('a dispatch\'s fallback catch', () => {
  test('marks only its own attempt, and nothing when it never got one', async () => {
    // The reviewer: the catch took the module's newest attempt, so an older dispatch's catch, run after a newer
    // compaction worked, marked that newer attempt failed. A stand-in engine, as the hook test kit can't time out.
    type Handler = (...args: unknown[]) => Promise<unknown>
    const handlers = new Map<string, Handler>(), catches = new Map<string, Handler>()
    const fakeOn = (event: string, ...args: unknown[]) => {
      handlers.set(event, args[args.length - 1] as Handler)
      return { catch(fn: Handler) { catches.set(event, fn) } }
    }
    registerCompaction(fakeOn as unknown as On)
    const marks: number[] = [], attempts: number[] = [], timers: (() => void)[] = []
    let release = () => {}
    const held = new Promise<void>((resolve) => { release = resolve })
    const helpers: { events: object[]; code: number; ready?: Promise<void> }[] = [
      { events: [{ event: 'cancelled' }], code: 1, ready: held },
      { events: [{ event: 'message', message: built }, { event: 'result', count: 1, stats: {} }], code: 0 },
    ]
    const engine = {
      env: { get: async (key: string) => ({ MV2_COMPACTION: '1', MV2_PYTHON: '/python', MV2_AGENT_DIR: '/agent' } as Record<string, string>)[key] },
      session: { id: async () => 'live-session' },
      process: {
        spawn({ input }: { input: string }) {
          attempts.push(JSON.parse(input).attempt)
          const helper = helpers.shift()!
          return {
            async *[Symbol.asyncIterator]() {
              await helper.ready
              for (const event of helper.events) yield { stream: 'stdout', text: JSON.stringify(event) + '\n' }
            },
            result: Promise.resolve({ code: helper.code, signal: null }),
          }
        },
        async run(argv: string[]) {
          const at = argv.indexOf('--compact-failed')
          if (at >= 0) marks.push(Number(argv[at + 1]))
          return { exitCode: 0, stdout: '', stderr: '' }
        },
      },
      ui: { log() {}, toast() {}, status() {} },
      fs: { exists: async () => false, write: async () => undefined },
      clock: { now: async () => 1200, after(ms: number, fn: () => void) { timers.push(fn) } },
    }
    const live = (aborted: boolean) => Object.assign(async () => undefined,
                                                      { signal: { aborted }, budget: { ms: 60000, remainingMs: 50000 } })
    const compact = handlers.get('session.compact')!
    const oldEvent = { trigger: 'manual', messages: offered }
    const old = compact(engine, oldEvent, live(true))
    for (let i = 0; i < 200 && attempts.length < 1; i++) await Promise.resolve()  // until its helper started
    await compact(engine, { trigger: 'manual', messages: offered }, live(false))
    const oldAttempt = attempts[0]!, newAttempt = attempts[1]!
    expect(newAttempt).toBeGreaterThan(oldAttempt)
    // The old dispatch times out now, after the newer one worked.
    catches.get('session.compact')!(engine, oldEvent, { called: false, error: { kind: 'timeout' } })
    catches.get('session.compact')!(engine, { trigger: 'manual', messages: [] }, { called: false, error: { kind: 'timeout' } })
    release()
    await old
    while (timers.length) timers.shift()!()
    for (let i = 0; i < 200; i++) await Promise.resolve()  // the refreshes' runs
    expect(marks).toEqual([oldAttempt])  // its own, which the store ignores as older; none for the event without one
  })
})
