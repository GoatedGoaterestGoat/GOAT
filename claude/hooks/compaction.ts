import type { EngineInterface, On, SessionCompactResult, SessionMessage } from 'claude-code'

// The compaction plugin's Claude side: its own Claude plugin, loaded by every
// bridged Claude launch where the compaction plugin is on. The launch sets
// MV2_COMPACTION=1 when compaction is enabled for this harness.
//
// Multiverse tree compaction for this session, when its universe enables it
// for the Claude harness (the launch sets MV2_COMPACTION=1).
//
// - session.compact: the session's /compact runs
//   `python -m multiverse.plugins run compaction install` (the compaction
//   plugin's helper action), which builds any summary trees
//   still missing, expands them by the agent's scheduler and streams back the
//   compacted conversation. Progress, retries and errors show in the status
//   line, as transcript notices and as toasts while it runs. The hook answers
//   with those messages, or skips with the reason: while tree compaction is on
//   it never hands the compaction to Claude's own summarizer, a transcript that
//   does not cover the live session included (the launch's PreCompact hook
//   refuses Claude's too). Once it is off for this session (the plugin
//   turned off, missing or broken, the harness turned off, settings it cannot
//   use), Claude compacts at once, without a restart. A subagent's own
//   compaction is left to Claude.
// - classic.PreCompact: "Summarize from here" and "Summarize up to here" in
//   Claude's rewind list run no session.compact, only this. While tree
//   compaction is on they are blocked with a sentence for the person, in place
//   of the launch's guard, whose whole command Claude would print.
// - classic.Stop: the main conversation's turn has ended. The background tree
//   builder is told when (its turn-end marker), so it builds that turn's tree
//   at once. It returns at once when a builder is running (which takes the new
//   marker up) or background building is off.
//
// - classic.SessionStart: every turn so far has ended, so the background builder
//   is told the session's start as a turn end: it builds what a lost turn end
//   left (a reload, a turn that ended in an error, a restart), when background
//   building is on.
//
// The status line's compaction item is a file: the compaction plugin
// writes status-items/compaction.txt whenever it learns where compaction
// stands (`status`, which `background` also runs, and each install), and the
// status line reads it like any plugin's item. These hooks have it learn that
// when the session starts, when a turn ends, every 15 s while a builder runs
// and after each /compact. The progress of a running /compact shares the
// plugin's one status slot (statusline.ts).
//
// The rows an install adds are found later from the transcript: they follow
// the compaction's boundary, as many as the install returned.

// The compaction plugin's helper actions, run with the agent's Python in its universe (MV2_UNIVERSE).
const HELPER = ["-m", "multiverse.plugins", "run", "compaction"] as const

type Event = { event: string; [key: string]: unknown }
// install's answer when tree compaction is off for this session now (the plugin is off, missing or broken here,
// so its helper never ran; or the plugin says so: the harness turned off, settings it cannot use, a pre-plugin
// compaction.json not converted yet): the hook hands the compaction to Claude.
const NATIVE = Symbol("native")
// What the compaction plugin's `status` helper action reports.
export type Status = { enabled?: boolean; trees?: number; turns?: number; missing?: number; building?: boolean; failed?: number }

// What the hooks last learned: whether a builder runs, so they keep looking while it does.
const known: { status?: Status; following: boolean } = { following: false }
const FOLLOW_MS = 15000, FOLLOW_ROUNDS = 40

// The last status a process printed, if it printed one.
export function parseStatus(stdout: string): Status | undefined {
  for (const line of stdout.split("\n").reverse()) {
    try {
      const event = JSON.parse(line) as Event
      if (event.event === "status") return event as Status
    } catch {
      // not a status line
    }
  }
  return undefined
}

function readStatus(stdout: string) {
  known.status = parseStatus(stdout) ?? known.status
}

// A helper that exited 1 having printed nothing on stdout never ran: mv2 refused it (the plugin is off, missing
// or broken here; mv2's own failures always exit 1). Tree compaction is then off for this session, as the guard
// counts it. A process stopped or timed out is not a refusal.
export function refused(exitCode: number | null, stdout: string): boolean {
  return exitCode === 1 && stdout.trim() === ""
}

// Tree compaction is off here: drop the status-line item the plugin can no longer update. The mod shows an
// empty item as nothing; the plugin writes it again once it is back on.
async function clearItem($: EngineInterface, directory: string) {
  known.status = undefined
  const path = `${directory}/status-items/compaction.txt`
  try {
    if (await $.fs.exists(path)) await $.fs.write(path, "")
  } catch {
    // the status line is best effort
  }
}

// A running /compact's progress: this plugin's own status slot, cleared when it ends.
function showProgress($: EngineInterface, line: string | undefined) {
  $.ui.status(line)
}
type Message = { keep: string } | { role: 'user' | 'assistant'; text: string; toolUses: unknown[]; toolResults?: unknown[] }

async function config($: EngineInterface) {
  const [enabled, python, directory, source, path] = await Promise.all(
    [$.env.get("MV2_COMPACTION"), $.env.get("MV2_PYTHON"), $.env.get("MV2_AGENT_DIR"), $.env.get("MV2_SOURCE"),
     $.env.get("PYTHONPATH")])
  // MV2_SOURCE, the running mv2's import root, goes first on PYTHONPATH for the helper's own child only, unless it is
  // already first there (the multiverse mod's rule): the helper then runs the mv2 that launched this agent, not
  // whatever mv2 the interpreter has installed.
  const first = (path: string, source: string) => path === source || path.startsWith(`${source}:`)
  const env = source
    ? { env: { PYTHONPATH: !path ? source : first(path, source) ? path : `${source}:${path}` } }
    : {}
  return { enabled: enabled === "1", python: python ?? "", directory: directory ?? "", env }
}

// `compacted`: Claude's own compaction just succeeded (tree compaction is off for the session), so no /compact has
// failed since; `failed`: this compaction failed, whether or not its helper could record it.
async function refresh($: EngineInterface, outcome?: { compacted: number } | { failed: number }) {
  const { enabled, python, directory, env } = await config($)
  if (!enabled || !python || !directory) return
  const mark = outcome === undefined ? []
    : "compacted" in outcome ? ["--compacted", String(outcome.compacted)] : ["--compact-failed", String(outcome.failed)]
  const result = await $.process.run(
    [python, ...HELPER, "status", "--agent-dir", directory, ...mark],
    { timeoutMs: 15000, ...env })
  if (result.exitCode === 0) readStatus(result.stdout)
  else if (refused(result.exitCode, result.stdout)) await clearItem($, directory)
}

// While a builder runs, look again every 15 s until it is done (at most 10 minutes per start).
function follow($: EngineInterface) {
  if (known.following || !known.status?.building) return
  known.following = true
  let rounds = 0
  const look = () => {
    refresh($).catch(() => undefined).finally(() => {
      rounds += 1
      if (known.status?.building && rounds < FOLLOW_ROUNDS) $.clock.after(FOLLOW_MS, look)
      else known.following = false
    })
  }
  $.clock.after(FOLLOW_MS, look)
}

function bar(done: number, total: number): string {
  const width = 8
  const filled = total > 0 ? Math.min(width, Math.round((done / total) * width)) : 0
  return "▰".repeat(filled) + "▱".repeat(width - filled)
}

function number(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) ? value : 0
}

function turn(value: unknown): string {
  return typeof value === "string" ? value.slice(0, 8) : "?"
}

// What an event is about, in words: a span summary ("summary of turns 1-20", as the engine names it), a turn, or
// the compaction itself.
function subject(event: Event): string {
  if (typeof event.where === "string" && event.where) return event.where
  return event.turn ? `turn ${turn(event.turn)}` : "compaction"
}

// The status line for one progress event.
export function progressLine(event: Event): string | undefined {
  const done = number(event.turns_done), total = number(event.turns)
  if (event.phase === "building") {
    return `compacting ${bar(done, total)} ${done}/${total} turns · turn ${turn(event.turn)}: ` +
      `${number(event.merges)} merges, ${number(event.merges_left)} to go`
  }
  if (event.phase === "summarizing") return `compacting · writing the ${subject(event)}`
  if (event.phase === "waiting") {
    return event.summary ? `compacting · waiting for the builder of the ${subject(event)}`
      : `compacting ${bar(done, total)} · waiting for the builder of turn ${turn(event.turn)}`
  }
  if (event.phase === "built") return `compacting ${bar(done, total)} ${done}/${total} turns`
  return undefined
}

// The log line for one error event: every error but a refusal is shown, retried or not. A refusal is shown only
// through its two notices (the first refusal and the backup taking over, as "notice" events) or the failure that
// says why it stopped the compaction: each try is in build.log (qa-compaction: seven lines for one refused turn).
export function errorLine(event: Event): string {
  const where = subject(event)
  const retry = event.retrying
    ? ` (retry ${number(event.attempt)}/${number(event.attempts)}${event.wait ? ` in ${Math.round(number(event.wait))}s` : ""})`
    : ""
  return `mv2 compaction: ${where}: ${String(event.kind)}: ${String(event.message)}${retry}`
}

// " (this time: proportional, budget 60000)" when the command's arguments set the scheduler.
// Image mode is left out: Claude always drops prompt images.
export function oneOff(stats: Record<string, unknown>): string {
  if (stats.scheduler_from !== "arguments" || typeof stats.scheduler !== "object" || stats.scheduler === null) return ""
  const settings = Object.entries(stats.scheduler as Record<string, unknown>)
    .filter(([key]) => key !== "image_mode")
    .map(([key, value]) => key === "scheduler" ? String(value) : `${key} ${String(value)}`)
  return ` (this time: ${settings.join(", ")})`
}

// The last failure notice shown. Claude retries an automatic compaction while the conversation stays over its
// limit, so an identical automatic failure is not shown again for 10 minutes (one long turn would fill the screen
// with it); each still fails, and the status line keeps saying so.
const lastFailure: { text?: string; at: number } = { at: 0 }
const REPEAT_MS = 10 * 60 * 1000

// Why Claude stopped this hook, as far as its contract says: next.signal aborts when the person interrupted, a
// hook above settled first, or the hook ran out of its budget, and only the budget is told apart (a metered one
// with nothing left). undefined: not stopped, so an error is the compaction's own.
export function stopped(next: { readonly signal?: { readonly aborted: boolean };
                                readonly budget?: { readonly ms: number; readonly remainingMs: number } }):
    "out of time" | "abandoned" | undefined {
  if (next.signal?.aborted !== true) return undefined
  const budget = next.budget
  return budget !== undefined && budget.ms > 0 && budget.remainingMs <= 0 ? "out of time" : "abandoned"
}

// The answers failed() gave: the status refresh after them records a failed /compact. The helper records its own
// failures; this covers the ones only the hook sees (it ran out of time, its helper stopped or answered wrongly),
// where the stopped helper records a cancel.
const failures = new WeakSet<object>()

// Each compaction attempt's number, increasing (its start time, never repeated): the install request carries it,
// and a failure the hook reports for it is recorded only while no newer attempt has started (Store.mark_failed).
let lastAttempt = -1
// Each dispatch's own attempt, for its fallback catch, which must never borrow a newer dispatch's number.
const attemptOf = new WeakMap<object, number>()
const CANCELLED = Symbol("cancelled")
const STOPPED = "mv2 compaction: stopped before it finished (interrupted, or another hook answered first)"

async function failed($: EngineInterface, trigger: string, reason: string): Promise<SessionCompactResult> {
  const text = reason.startsWith("mv2 compaction") ? reason : `mv2 compaction: ${reason}`
  const now = await $.clock.now()
  if (trigger !== "auto" || lastFailure.text !== text || now - lastFailure.at >= REPEAT_MS) {
    $.ui.log(text)
    $.ui.toast(text, { timeoutMs: 10000 })
    lastFailure.text = text
    lastFailure.at = now
  }
  const answer = { skip: text }
  failures.add(answer)
  return answer
}

async function install($: EngineInterface, trigger: string, instructions: string | undefined,
                       messages: readonly SessionMessage[], attempt: number):
    Promise<SessionCompactResult | typeof NATIVE | typeof CANCELLED> {
  const { python, directory, env } = await config($)
  if (!python || !directory) return failed($, trigger, "MV2_PYTHON or MV2_AGENT_DIR is missing from this session")
  const offered = new Map<string, SessionMessage>()
  for (const message of messages) if (message.handle !== undefined) offered.set(message.handle, message)
  // The session Claude runs now: after an in-pane /resume it is not the one mv2 recorded, and install then fails
  // the compaction naming this one.
  let session: string | null = null
  try {
    session = await $.session.id()
  } catch {
    session = null
  }
  const request = JSON.stringify({
    trigger, instructions: instructions ?? null, session, attempt,
    offered: [...offered.values()].map((message) => ({ handle: message.handle, role: message.role })),
  })
  showProgress($, "compacting…")
  const child = $.process.spawn({
    argv: [python, ...HELPER, "install", "--agent-dir", directory], input: request, ...env })
  const returned: Message[] = []
  let buffer = "", stderr = "", result: Event | undefined, failure: string | undefined, unavailable: string | undefined
  let events = 0, cancelled = false
  const handle = (event: Event) => {
    events += 1
    if (event.event === "progress") {
      const line = progressLine(event)
      if (line !== undefined) showProgress($, line)
    } else if (event.event === "error") {
      const line = errorLine(event)
      if (event.kind !== "refused") {
        $.ui.log(line)
        $.ui.toast(line, { timeoutMs: 8000 })
      }
      if (event.retrying && event.wait) {
        showProgress($, `compacting · ${String(event.kind)} on ${subject(event)}, retrying in ${Math.round(number(event.wait))}s`)
      }
    } else if (event.event === "log") {
      $.ui.log(`mv2 compaction: ${String(event.message)}`)
    } else if (event.event === "notice") {  // for the person: a turn first refused, and the outcome
      const line = `mv2 compaction: ${String(event.message)}`
      $.ui.log(line)
      $.ui.toast(line, { timeoutMs: 8000 })
    } else if (event.event === "message") {
      returned.push(event.message as Message)
    } else if (event.event === "result") {
      result = event
    } else if (event.event === "failed") {
      failure = String(event.message)
    } else if (event.event === "unavailable") {
      unavailable = String(event.message)
    } else if (event.event === "cancelled") {  // the helper was stopped: the caller knows why
      cancelled = true
    }
  }
  for await (const { stream, text } of child) {
    if (stream === "stderr") {
      stderr = (stderr + text).slice(-2000)
      continue
    }
    buffer += text
    let newline = buffer.indexOf("\n")
    while (newline >= 0) {
      const line = buffer.slice(0, newline).trim()
      buffer = buffer.slice(newline + 1)
      newline = buffer.indexOf("\n")
      if (!line) continue
      let event: Event | undefined
      try {
        event = JSON.parse(line) as Event
      } catch {
        stderr = (stderr + line + "\n").slice(-2000)
      }
      if (event !== undefined) handle(event)
    }
  }
  const exit = await child.result
  if (cancelled) return CANCELLED
  if (unavailable !== undefined && exit.code === 0) {
    $.ui.log(`mv2 compaction: ${unavailable}; Claude compacts this time`)
    return NATIVE
  }
  if (events === 0 && refused(exit.code, "")) {
    // mv2 refused to run the plugin's install: tree compaction is off for this session.
    const said = stderr.trim().split("\n").slice(-1).join(" ")
    $.ui.log(`mv2 compaction: tree compaction is not on here${said ? ` (${said})` : ""}; Claude compacts this time`)
    await clearItem($, directory)
    return NATIVE
  }
  if (failure !== undefined) return failed($, trigger, failure)
  if (result === undefined || exit.code !== 0) {
    const how = exit.signal ?? `exit ${exit.code}`
    const said = stderr.trim().split("\n").slice(-3).join(" ")
    return failed($, trigger, `the compaction process stopped (${how})${said ? `: ${said}` : ""}`)
  }
  const count = number(result.count)
  if (returned.length !== count || count === 0) {
    return failed($, trigger, `expected ${count} messages from the compaction, received ${returned.length}`)
  }
  const answer: SessionMessage[] = []
  for (const message of returned) {
    if ("keep" in message) {
      const kept = offered.get(message.keep)
      if (kept === undefined) return failed($, trigger, `the compaction kept a row Claude did not offer (${message.keep})`)
      answer.push(kept)
    } else {
      answer.push(message as unknown as SessionMessage)
    }
  }
  const stats = (result.stats ?? {}) as Record<string, unknown>
  $.ui.log(`mv2 compaction: ${number(stats.turns)} turns, ${number(stats.summarized)} summarized, ` +
    `about ${number(stats.tokens_before)} → ${number(stats.tokens_after)} tokens${oneOff(stats)}`)
  return { messages: answer }
}

// What Claude shows for its rewind list's two summary options while tree compaction is on. A /compact never gets it:
// session.compact answers every one, a failed one included, and the one it hands to Claude is for when it is off.
const OWN_SUMMARIES = "Tree compaction is on, so Claude's own summaries are blocked. Use /compact, or turn tree " +
  "compaction off to use this."

// Whether the guard, asked as the launch's PreCompact hook asks it, refuses Claude's own compaction (exit 2): tree
// compaction is on for this session now. No answer is a no: the launch's hook runs next and decides.
async function guarded($: EngineInterface, input: unknown): Promise<boolean> {
  const { enabled, python, env } = await config($)
  if (!enabled || !python) return false
  try {
    const result = await $.process.run([python, ...HELPER, "guard"],
      { stdin: JSON.stringify(input), timeoutMs: 15000, ...env })
    return result.exitCode === 2
  } catch {
    return false
  }
}

// The turn-end call (background) did not finish, as when it ran out of time. Nothing is lost: a builder it started
// runs on, the next turn end or session start records every turn that has ended, and /compact builds whatever trees
// are still missing. It never means a build failed.
function turnEndFailed($: EngineInterface, error: unknown) {
  $.ui.log(`mv2 compaction: the turn-end update did not finish (${String(error)}); trees still missing are built ` +
    "later, or by /compact")
}

async function background($: EngineInterface) {
  const { enabled, python, directory, env } = await config($)
  if (!enabled || !python || !directory) return
  const ended = await $.clock.now()
  const result = await $.process.run(
    [python, ...HELPER, "background", "--agent-dir", directory, "--turn-ended", String(ended)],
    { timeoutMs: 15000, ...env })
  if (refused(result.exitCode, result.stdout)) {
    // Tree compaction is off for this session now: nothing to build, and nothing to say at every turn end.
    await clearItem($, directory)
    return
  }
  if (result.exitCode !== 0) {
    $.ui.log(`mv2 compaction: the background builder did not start: ${result.stderr.trim()}`)
    return
  }
  readStatus(result.stdout)
  follow($)
}

export function registerCompaction(on: On) {
  on("session.compact", async ($, e, next) => {
    const { enabled } = await config($)
    if (!enabled || e.agentId !== undefined) return next(e)
    if (e.trigger === "precompute") return { skip: "mv2 compaction builds the compacted conversation itself" }
    lastAttempt = Math.max(Math.floor(await $.clock.now()), lastAttempt + 1)
    const attempt = lastAttempt
    attemptOf.set(e, attempt)
    // Stopped (its stream threw as the dispatch aborted, or its helper said it was cancelled): only an exhausted
    // budget is told apart, and it is a failure; anything else is a neutral stop.
    const onStop = async (error?: unknown): Promise<SessionCompactResult> => {
      const why = stopped(next)
      if (why === "out of time") {
        return failed($, e.trigger, `the compaction ran past the ${Math.round(next.budget.ms / 1000)} s Claude gives its hook`)
      }
      if (why === "abandoned" || error === undefined) {
        $.ui.log(STOPPED)
        return { skip: STOPPED }
      }
      return failed($, e.trigger, `unexpected error: ${error instanceof Error ? error.message : String(error)}`)
    }
    let answer: SessionCompactResult | typeof NATIVE
    try {
      const result = await install($, e.trigger, e.instructions, e.messages, attempt)
      answer = result === CANCELLED ? await onStop() : result
    } catch (error) {
      answer = await onStop(error)
    } finally {
      showProgress($, undefined)
    }
    if (answer !== NATIVE) {
      const outcome = failures.has(answer) ? { failed: attempt } : undefined
      $.clock.after(0, () => { refresh($, outcome).catch(() => undefined) })
      return answer
    }
    let compacted = false
    try {
      const result = await next(e)
      compacted = result !== undefined && "messages" in result
      return result
    } finally {
      $.clock.after(0, () => { refresh($, compacted ? { compacted: attempt } : undefined).catch(() => undefined) })
    }
  }).catch(($, e, next) => {
    if (next.called) return undefined
    // Its own dispatch's attempt (the store ignores it once a newer one started); none if it never got one.
    const attempt = attemptOf.get(e)
    if (attempt !== undefined) $.clock.after(0, () => { refresh($, { failed: attempt }).catch(() => undefined) })
    return { skip: `mv2 compaction: ${next.error.kind === "timeout" ? "the hook ran out of time" : next.error.message ?? "failed"}` }
  })

  on("classic.PreCompact", async ($, e, next) => {
    const own = e.trigger === "manual" && e.agent_id === undefined
    return own && await guarded($, e) ? { block: OWN_SUMMARIES } : next(e)
  })

  // A new or resumed session: every turn so far has ended, so catch up on any
  // whose end was lost, as at a turn end.
  on("classic.SessionStart", async ($, e, next) => {
    const result = await next(e)
    known.status = undefined
    $.clock.after(0, () => {
      background($).catch((error) => turnEndFailed($, error))
    })
    return result
  })

  // A hot reload (the mod's files changed) starts this module's variables over
  // and cancels its timers: learn the status again. It also fires once at the
  // session's start, beside classic.SessionStart. (index.ts holds the unmatched
  // session.start hook; this one is matched.)
  on("session.start", { isInteractive: true }, async ($, e, next) => {
    const result = await next(e)
    $.clock.after(0, () => {
      refresh($).then(() => follow($)).catch(() => undefined)
    })
    return result
  })

  // The main conversation's turn has ended (a subagent's end is SubagentStop).
  // Awaited, not left on a timer: a reload at the turn's end would cancel it.
  on("classic.Stop", async ($, e, next) => {
    const result = await next(e)
    try {
      await background($)
    } catch (error) {
      turnEndFailed($, error)
    }
    return result
  })
}
