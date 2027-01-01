# Tree compaction

Multiverse can compact an agent's conversation itself, in place of its harness's
own summary. Each turn of the conversation gets a **summary tree**, built in the
background as the turn ends. When the session compacts, each turn's tree is
expanded to the share of a budget its scheduler gives it, and the old turns are
replaced by those partially expanded summaries. It is the same conversation in
the same session: the agent keeps its identity and system prompt. In a long
conversation the oldest turns are replaced by **span summaries** of 100 turns
and more, so a conversation of any length compacts to a bounded size.

The algorithm is Multiverse v1's (`multiverse-plugin/vendor/compaction`), with
the same parser, merge prompts, schedulers and expansion. Claude uses its
`session.compact` hook. For Codex, mv2 asks for a replacement after a turn
ends and checks it before changing the session. GOAT is the `compaction`
plugin, in its own repository (GOAT), which an mv2 checkout includes as its
`plugins/compaction` submodule: its engine (`engine/`) is independent of any
harness, each harness family has a source
(`sources/`), and Claude Code is the first harness that supports it. It reaches
mv2 only through the plugin API (`multiverse.plugins.api`, and
`multiverse.plugins.ui` for its screens).

## How it works

- **Turns and leaves.** A turn is one prompt and everything the agent did until
  the next prompt. Its compactable content is a list of leaves, as v1 reads
  them: text, messages from you, and tool exchanges. A tool
  call and its result are always one leaf (v1's `auto_merge_tool_pairs`), so
  no merge can separate them; left apart, Sonnet split about one pair in
  twelve in v1's cached trees, nearly always right between a call and its
  result. The prompt itself is always
  kept verbatim. Prompts Claude answered together in one request (several
  messages mv2 delivered at once, prompts queued while Claude was busy,
  notices of background tasks delivered together) are one turn, as mv2 reads
  them, and every one of them is its prompt: kept word for word, and sent back
  as Claude stored them, one message each. A message you send while the agent
  works (a steer) arrives after its reply has begun and is a leaf. Messages at
  the end of the newest turn that nothing has answered yet stay whole after
  the rest of that turn, whatever the scheduler or budget, and their tokens
  come off the budget first: summarized into the turn, the agent would go on
  as if nothing had been asked. A turn the harness marks as not conversation (for Claude, a
  display-only command such as `/compact`, `/context` or `/model`) is left out
  entirely: never summarized, never kept. The Claude mod's `/multiverse inbox`
  and `/multiverse send` runs are the exception: they carry the inbox it read
  and the messages it sent, so each is a turn of its own, the command as its
  prompt and its recorded output as its leaf. Where Claude stores a run's
  arguments, `/multiverse list` and `/multiverse <name>` are left out; the
  prompt `<name>` submits is an ordinary turn either way. Claude Code 2.1.332
  stores every `/multiverse` run without its arguments, so an inbox read looks
  like a bare `/multiverse`, and so do `list` and `<name>`: a run stored
  without arguments is kept whenever its output reached the model, whatever it
  ran. Output Claude marks display-only is never sent to the model, and stays
  out.
- **No thinking.** Unlike v1, thinking is no part of compaction: it is not a
  leaf, the merge model never sees it, and it is never delivered. The size of
  a conversation before compaction includes its thinking; afterwards there is
  none. See Limits for why.
- **Trees.** A model builds each turn's tree bottom up: on each step it merges one
  contiguous span of the current frontier into a summary node, until one root
  covers the turn. Node IDs follow merge order.
- **Expansion.** A turn whose share covers all of its leaves stays raw. Any other
  turn starts from its root and undoes the newest merges while the next one still
  fits its share.
- **Budget.** As in v1, `budget` covers the whole compacted conversation.
  Prompt text is always kept and comes off the top. Prompt images follow
  `image_mode`: `budget_fit` (the default) keeps the newest prompts' images
  while they fit half of what is left, `keep_all` keeps every one and
  `drop_all` none; a dropped image leaves a note in its prompt. A harness that
  cannot deliver images (Claude, below) always drops them. A scheduler
  shares the rest among the turns' assistant content:
  - `last_k_raw`: the last `k` turns whole; what is left shared by the earlier
    ones by size. Unlike v1, the last `k` (and their prompt images) stay raw
    even when they exceed the budget, so a budget of 0 summarizes every earlier
    turn to its root.
  - `proportional`: by turn size, tool output included (as in v1 with tool
    pairs joined).
  - `uniform`: equal shares.
  - `recency_boosted`: proportional, with recent turns weighted up to
    `recency_ratio` times, halving over `recency_half_life` turns.

- **Span summaries.** A tree compacts its turn to its root, but no further, so a
  long conversation still keeps one root per turn. Spans of turns therefore get
  summaries of their own: one per 100 turns, then one per ten of those (1,000
  turns), then one per ten of those (10,000), and so on. The sizes are fixed,
  since changing them would mean rebuilding every summary.
  - **Which are used.** A 100-turn summary once 100 more turns have completed
    after it, so the newest 100 to 199 turns are always compacted turn by turn,
    by the scheduler above. A higher summary as soon as all ten of its children
    are used. From the first turn on, the largest usable summary at each
    position is used. At 276 turns: turns 1 to 100 as one summary, then 101 to
    276 turn by turn. At 19,000: one 10,000-turn summary, eight of 1,000 turns,
    nine of 100 turns, then turns 18,901 to 19,000 turn by turn.
  - **How they are built.** One model call each, with the builder settings
    below. A 100-turn summary is written from its turns each at its tree's root
    (the prompt verbatim, then the root's summary of the agent's work); a higher
    one from its ten children. Before them comes everything earlier in the
    conversation, as compact as the summaries already built allow, as context
    only. The model is asked for a summary of at most 2,000 words, inside
    `<summary>` tags, covering the user's requests, decisions and constraints
    (with the user's own words where they matter), files and code, errors and
    fixes, the work completed, open items and the context for carrying on, the
    sections of Claude Code's own summary of an earlier part of a conversation.
    It leaves out what the harness puts around the conversation (reminders,
    account details, tool listings), which the agent still has.
  - **When the turns are grouped anew.** mv2 now reads prompts Claude answered
    together as one turn, and a scheduled task's firing that Claude stored
    hidden as a turn of its own. Nothing built before is built again: GOAT
    carries what it built over once per agent, without a model call. `mv2
    update` does it in the universe it updates and its subverses, for each agent
    not being built or compacted right then, within the time the update gives
    plugins. It uses no model, so it does this also where the builder's model
    needs a `mv2 refresh --apply` before agents start. Any other agent is converted the first time GOAT reads its turns,
    or with `mv2 plugins migrate --apply`; until the last one there is,
    `mv2 doctor` names each agent the update step left, with why: as a note
    when it only left agents for later (plugin API 1.29; an older mv2 calls
    it a failure), and as a failure when one could not be converted.
    An `mv2 update` from an older mv2 does it too, since the older updater runs
    this mv2's `mv2 plugins migrate --apply`. A batch's reply tree moves to the batch's turn.
    Each span summary keeps its text, with the range its turns have now, so
    "Summary of turns 1–100" may become "1–97". A summary that ended inside a
    batch ends before it, and the next one takes the whole batch. Later
    summaries go on from where the kept ones end, 100 turns each. A tree of a
    turn a firing used to be part of is built again if a compaction needs it.
    What it changes is copied to `regroup-backup/` first, and `regroup.json`
    records it.
  - **How they are delivered.** Each summary is a user message, first in the
    compacted conversation, headed with the turns it covers: "Summary of turns
    601–700 of this conversation:". It covers both your requests and the agent's
    work, so unlike a turn's summary it is not written as the agent's own reply.
    A summary never changes once built, so the start of the compacted
    conversation stays the same from one compaction to the next.
  - **When they are built.** The background builder builds each summary as soon
    as it becomes usable (at the end of turn 800, the one for turns 601 to 700),
    children before parents, oldest first. A compaction that needs one not built
    yet builds it then; one that cannot be built stops the compaction with the
    reason, as a missing tree does. A summary is only built once every one of
    its turns has its tree, and is built again when what it was built from
    changes: one of its turns (its prompt or response, even an edit of the same
    size, not just its ID), or one of the turns behind the earlier summaries it
    saw as context. An earlier summary written again from the same turns (after
    a damaged record, say) does not rebuild it, and turns added after it never
    change it.
  - **Budget.** The summaries' size comes off the top of `budget`, like prompt
    text; the scheduler shares the rest among the turns after them.

## Configuration

Compaction is the `compaction` plugin. `plugins.json` turns it on or off
for a universe or subverse (`mv2 plugins enable compaction`, or the dashboard's
Plugins screen), and `plugin-settings/compaction.json` configures it. While it
is on it applies to Claude unless you set `harnesses.<name>.enabled: false`.
Codex is off until its own `harnesses.<name>.enabled: true`
turns it on, so it can't start refusing that harness's launches in a universe
that already uses GOAT. A harness with no default builder model asks you to set
`harnesses.<name>.builder.model` before it builds. The scheduler
`default` is shared by every harness, and `harnesses.<name>` (by its directory
under `harnesses/`) may replace it. Tree building belongs to one harness, since
its transcripts and models are its own: `builder` exists only under
`harnesses.<name>`. The harness supplies the defaults of its model, fallback
model, effort and own options, and checks them.

Replacing what an agent's model sees needs the plugin's `rewrite` access level.
A universe with no recorded grant has it from the plugin's request. Where a
person recorded a lower grant, Claude agents at `act` still start, but each
compaction fails with `run mv2 plugins grant compaction rewrite`, never falling
back to the harness's own, and the background builder waits, spending nothing,
until the level is there. Where the universe's access ceiling holds the plugin
lower, raise the ceiling first. `mv2 doctor` says which, first.

```json
{
  "schema": 2,
  "default": {"scheduler": "last_k_raw", "k": 2, "budget": 0, "image_mode": "budget_fit"},
  "harnesses": {
    "claude": {
      "builder": {
        "model": "sonnet",
        "fallback_model": null,
        "effort": "medium",
        "claude_max_retries": 3,
        "background": true,
        "concurrency": 1,
        "turn_retries": 3,
        "rate_limit": {"retries": 10, "wait_seconds": {"first": 20, "multiplier": 2, "max": 300}}
      }
    }
  }
}
```

| Field | Meaning |
| --- | --- |
| `harnesses.<name>.enabled` | `false` keeps this harness's sessions on their own compaction while the plugin is on. Turning it (or the plugin) off takes effect at once, in running agents too: their next `/compact` is the harness's own. Turning it on reaches an agent at its next launch; one launched with compaction on and turned off meanwhile gets it back at once. |
| `default` | The scheduler of every agent that has none of its own, its budget and `image_mode`. |
| `builder.model`, `builder.effort` | The harness's model that writes summaries, and its effort. Claude: default `sonnet`, efforts `low` to `max` (default `medium`). A model that takes no effort builds without one, such as `sonnet` on a provider that serves it as `claude-sonnet-4-5` (Bedrock, by mv2's table for Claude Code 2.1.332). |
| `builder.fallback_model` | Takes over a turn that `model` still refuses after `turn_retries`, from the merges already made. `null`, or no setting, means the harness's default; `false` means none, and the turn fails instead. Claude: default `claude-sonnet-4-6`. A universe whose `harness.json` lists its models without the default skips it with no note, and the refused turn's notice says how to allow it; a fallback you name that the harness won't run (one `harness.json`'s `models` leaves out) is noted in the settings' notes (`mv2 plugins info`, `mv2 doctor`, the Plugins screen). Either way compaction stays on and builds with `model`, and a turn it still refuses fails. A fallback that is the same model as `model` on this provider (`sonnet` is Sonnet 4.6 on some) is skipped too. An older GOAT refuses `false`, so remove it before going back to one. Until 2026-12-06 `null` meant none, which GOAT's own defaults file wrote into every universe that turned compaction on. Sonnet 5.5's safeguards flag some turns, and one turn that cannot be built stops the whole compaction. Sonnet 4.6 refused nothing in testing but builds nearly flat trees (a 22-leaf turn in 2 merges, where Sonnet 5.5 made 6 nested ones), so it serves only as the fallback. |
| `builder.claude_max_retries` | Claude: how often its run retries a failed request itself before GOAT's own retries (Claude Code's `CLAUDE_CODE_MAX_RETRIES`, 0-15, default 3). It is the builder's `transport_retries`, which a later harness may store under that name; for Claude it keeps this name, which a GOAT before 469dd94 also reads, so going back to an older GOAT keeps compaction on. `transport_retries` is refused for Claude (by `mv2 plugins settings --set`, launches and `mv2 doctor`), naming the key to use; the neutral name becomes Claude's once those GOATs are gone. |
| `builder.background` | Build each turn's tree as soon as the turn ends. |
| `builder.concurrency` | How many turns are built at once (each turn's merges run one after another). |
| `builder.turn_retries` | Immediate retries of a turn whose build failed (a refusal, an unusable reply, a crash), resuming from the merges that succeeded. Never after a usage limit or a merge the harness can't run as it is (its context too long, a request refused before anything is sent, the harness unavailable), where a retry can't help; a run cancelled under it stops the build without recording a failure. |
| `builder.rate_limit.retries`, `wait_seconds` | Retries of one merge call that was rate limited, overloaded or failed in the API, waiting `first` seconds, multiplied by `multiplier` each time up to `max`. |

A missing settings file means the defaults above. A top-level `enabled` is
refused: `plugins.json` is the switch.

**Settings GOAT doesn't know.** A key GOAT doesn't know is ignored, never
refused, so a file a newer GOAT wrote keeps an older one working. That
includes a builder option the harness's defaults don't name; Claude has none
besides `claude_max_retries`. But it is named, so a typo stays visible:
`mv2 doctor` and the settings screen say
`…/compaction.json: unknown setting harnesses.claude.builder.efort: ignored`,
and `mv2 plugins info` and `mv2 plugins settings` list it among the settings'
notes (mv2's plugin API 1.15).
`mv2 plugins settings --set` refuses a key GOAT doesn't know that the file
doesn't already hold, and writes nothing. A known key with a bad value still
turns compaction off, as above.

**Before the plugin: `compaction.json`.** Universes made before compaction
became a plugin have `compaction.json` at their root (`"schema": 1`), with a
top-level `enabled` (off by default) and `harnesses.<name>.enabled` deciding
which harnesses compact. mv2 converts it once, the first time an `mv2` command
or a plugin helper runs in that universe (or `mv2 update` runs, or `mv2 plugins
migrate --apply`), with a one-line notice: the plugin is turned on in
`plugins.json` where the old file left compaction on for some harness;
`plugin-settings/compaction.json` keeps everything else, and writes out
`harnesses.<name>.enabled` for every harness the old file names and every
harness of the universe that can compact, as the old file resolved it (so
converting never turns a harness on or off: with an old file of top-level off
and `claude` on, a `claude-opus` harness stays off); and the
old file goes to the universe's trash. Codex and its aliases stay off during
conversion. Each needs an explicit opt-in after migration. The plugin itself never
reads `compaction.json`. Until it is converted (a conversion that failed, say,
because the file is invalid), agents that would use compaction don't start in that
universe, and saving settings is refused. In an agent that is already running, the
guard and the `/compact` hook leave that compaction to the harness. The refused
launch, the capability and `mv2 doctor` all say "compaction.json has not been
converted: run mv2 plugins migrate". Its defaults never stand in for the real
settings.

Each agent can have its own scheduler; without one it follows the current
default:

```sh
mv2 compaction worker                                  # settings, trees, recent errors
mv2 compaction worker --scheduler proportional --budget 60000
mv2 compaction worker --scheduler last_k_raw --k 4 --budget 20000
mv2 compaction worker --image-mode drop_all             # never keep prompt images
mv2 compaction worker --use-default                     # back to the universe default
mv2 compaction worker --plan                            # each turn's share, raw or summarized
mv2 compaction worker --build                           # build the trees and summaries a compaction needs now
```

`--plan` plans what a compaction now would do: the span summaries it would use
(`summaries`, each with whether it is built), and per turn its share, or, for a
turn a summary stands for, that summary (`summary`, such as `1–100`). Such a
turn needs its tree only while no built summary covers it. The dashboard's
preview shows the same. `--build` builds the missing trees, then the missing
summaries, then the trees the plan needs once their size is known, and exits 1
when a tree or summary could not be built, or when it was cancelled. Ctrl-C cancels it: each turn stops at its next step and the merge
in flight is stopped; a second Ctrl-C interrupts at once.

## Files

Everything belongs to the agent, under `state/agents/<id>/compaction/`, and is
written only while the agent exists (its folder holds `properties.json`): a
builder or helper that outlives its agent (removed, or moved to the trash while
a build or a turn end's `settle` ran) stops and writes nothing, so it never
recreates the folder.

| Path | Contents |
| --- | --- |
| `config.json` | The agent's own scheduler. |
| `trees/<turn>.json` | One tree per turn: summaries and structure, with leaves referenced by the harness's row IDs, not copied. A tree whose turn now reads differently is rebuilt. |
| `trees/<turn>.lock` | Held by the process building that turn. |
| `summaries/<level>-<first>-<last>.json` | One span summary: its text, a digest of what it was built from (its turns, and what the earlier summaries it saw were built from) and the model that wrote it. Its size is taken from its text; a damaged record is built again. |
| `summaries/<level>-<first>-<last>.lock` | Held by the process building that summary. |
| `build.log` | Every build event, including errors that a retry later recovered from. |
| `status.json` | The current activity, the last 20 errors and turns whose build failed. |
| `turn-end.json` | Where the newest finished turn ended (the harness's marker). |
| `installs/<id>.json`, `installed.jsonl` | What each compaction installed, so later reads can leave those rows out. |
| `regroup.json` | That the summaries built before mv2 grouped turns as it does now were carried over, and the span summaries kept from then with the ranges they cover now. |
| `regroup-backup/<time>/` | The trees and span summaries as they were before they were carried over. Undo by moving them back and removing `regroup.json`. The next conversion counts only the summaries moved back: one already carried over or built since is never counted again, and is used only where it still fits. |

The native transcript is the source of every leaf, so it must be kept: Claude
Code's `cleanupPeriodDays` should be large.

## Compacting a session

On Claude Code, the harness runs the plugin's `install` helper
action (`python -m multiverse.plugins run compaction install`). It allocates the budget, builds any tree still missing (or waits for
the background builder working on that turn), expands the trees and streams the
result back. Turns kept whole never wait for a tree. Progress, retries and
errors are reported as they happen.

Every helper call the harness makes (the guard, `install`, `status`,
`background`) puts `MV2_SOURCE`, the import root of the mv2 that launched the
agent, first on that call's own `PYTHONPATH`, unless it is already first there.
So it runs that mv2, not whatever
mv2 the interpreter has installed, as in a run copy, a worktree or a
non-editable install. The agent's own environment is left alone.

If anything fails (a turn whose tree cannot be built, a crash, a settings file
it cannot read, its own files it cannot write, as on a full disk), the
compaction is abandoned with the reason and the conversation stays as it was.
It never falls back to the harness's own compaction: someone who turned tree
compaction on chose it over the harness's summary, and one such summary would
also change what later tree compactions work from. That includes a harness
record that does not cover the live session, where installing would replace the
conversation with the part it does cover: the compaction fails, and the notice
says what would let the session compact again.

### One-off scheduler settings

The compaction command's arguments set the scheduler for that compaction only;
the agent's saved scheduler (or the universe default) stays as it is. In Claude
Code that is the text after `/compact`. Arguments start from the scheduler in
effect and change only what they name:

| Argument | Meaning |
| --- | --- |
| `last_k_raw`, `proportional`, `uniform`, `recency_boosted` | The scheduler. A different one keeps the budget and `image_mode` and takes its own defaults for the rest. |
| a number: `60000`, `60k`, `1.5m` | The budget, in tokens. |
| `scheduler=NAME` | The scheduler, as above. |
| `budget=N` | The budget, as above (`k` and `m` suffixes allowed). |
| `k=N` | `last_k_raw`: how many recent turns stay whole. |
| `recency_ratio=X`, `recency_half_life=N` | `recency_boosted`: weight of the newest turn, and turns until it halves. |
| `image_mode=MODE` | `budget_fit`, `keep_all` or `drop_all` (Claude always drops prompt images). |

Keys may be written with `-` for `_`, in any order, each at most once. For
example:

```text
/compact                         the agent's scheduler, unchanged
/compact 60k                     the agent's scheduler with a budget of 60000
/compact proportional 60k        proportional, budget 60000
/compact k=4                     last_k_raw keeping the last 4 turns whole
/compact recency_boosted budget=40k recency_ratio=4
```

Anything else (free-text instructions, an unknown setting, a value out of
range, a setting the chosen scheduler does not take, such as `k` with
`proportional`) refuses the compaction with a message listing what is
accepted, before any work; the conversation stays as it was. Tree compaction
cannot follow free-text instructions: its summaries are written ahead of time,
per turn. The result line names the settings used, e.g. `(this time:
proportional, budget 60000)`; image mode is left out of it. To change an agent's scheduler for good, use `mv2
compaction AGENT --scheduler ...` or the dashboard (`P`, then compaction's
Configure: its settings screen, where Enter on an agent opens that agent's).
Where compaction is off, the screen still shows and saves its settings, so it
can be set up before it is turned on; from plugin API 1.13 it lists no agents
there until compaction is on.

## Codex

GOAT is off by default on Codex. Each harness definition has its own
switch, even when several use the Codex adapter. In the compaction settings,
set `harnesses.<name>.builder.model` to an allowed model and explicitly set
`harnesses.<name>.enabled` to `true`. There is no default Codex builder.
You can save the settings while GOAT is off. Launch requires a working
model catalog and a supported model and effort. A backup the harness cannot
run is skipped. Codex ignores `builder.transport_retries`. Use
`builder.turn_retries` to retry failed turns.

If GOAT is on for a Codex harness, launching an agent there requires
`rewrite` access. If you previously granted GOAT only `act`, run
`mv2 plugins grant compaction rewrite` in that universe or set
`harnesses.<name>.enabled` to `false` to launch that definition without GOAT.

By default, GOAT compacts after a turn ends at or above **65%** of the
usable context window Codex reports. To change it, set
`harnesses.<name>.trigger_percent` to a whole number from 1 to 75.
`mv2 compaction AGENT` and the harness's section of the dashboard settings
show the threshold for the next launch.

Codex can try to compact mid-turn. The earlier GOAT threshold gives the
next turn more room, though one long turn can still cross both thresholds.
In Codex 0.180.0, mv2 sets the native threshold to 90% of the full model
window. For example, with 100,000 tokens in the full window and 95,000
usable, GOAT's default is 61,750 tokens and Codex's threshold is 90,000.

Changing the Codex trigger leaves the compacted history's token budget
and Claude Code's own compaction trigger unchanged.

The launch requires mv2 to support a protected checkpoint for that session.
A normal shared Codex service cannot guarantee exclusive access. If the
harness cannot protect the session, launch fails while this setting is on.
Changing the setting cannot convert an existing shared conversation.

When a turn ends and compaction is due, mv2 holds input and asks GOAT for
the conversation at a specific transcript position. GOAT can finish missing
summaries within the time and token limits mv2 supplies. It omits reasoning
and previous checkpoints, preserves prompts, and keeps tool calls paired
with their results. A completed script that ran shell commands goes back
as its source and output, without the record of the commands inside it.
That is what the model saw in Codex's default exec mode, except that Codex
rebuilds a script's leading `// @exec:` options line with its own spacing
and key order. With `[features.code_mode] experimental_show_cell_overhead`
on, its wall-time line also loses the split into code-mode time and
overhead and is rounded to tenths of a second; the shell output is
unchanged. In direct mode the model would see that script in another
form, so mv2 refuses such a checkpoint: "A kept Codex script requires an
exec-mode checkpoint target." A gap or an incomplete kept pair stops
compaction, and so does any other script content a replacement can't carry.
GOAT records its answer in `offers/`. Only mv2 can confirm installation.
The adapter is responsible for restoring trusted setup and checking the
session before mv2 releases held messages.

## Claude Code

Compaction needs the `multiverse` mod (`"inbox_bridge": true`). An enabled launch
sets `MV2_COMPACTION=1` for the mod and adds a `PreCompact` hook to its settings.

- **`/compact`** runs the mod's `session.compact` hook, which returns the
  compacted conversation in place of the old turns, every message built from
  the transcript's content: prompts and your messages as user text, summaries
  as plain first-person text (without v1's "Compacted summary" label), and
  each tool exchange as its call followed at once by its result. A call or
  result left unpaired (a session cut off mid-call) gets v1's placeholder:
  "(result summarized)" for a missing result, a `summarized_tool` call for a
  missing call. Claude writes a boundary, those
  rows and the `/compact` command's own rows, and re-announces its tool, agent,
  MCP and skill listings on the next turn. Its arguments are one-off scheduler
  settings (see [One-off scheduler settings](#one-off-scheduler-settings)).
  While it runs, the status line shows
  a progress bar, and every error and retry also appears as a transcript
  notice and a toast.
- **Nothing is kept by reference.** The hook could hand back a row Claude
  offered it, but Claude 2.1.287 stores such a row again with its old links: a
  kept tool result hangs off the call from before the compaction, and a kept
  response keeps its message ID, so loading the session again (Claude's own
  resume) brings back the old rows beside the copies. A built message cannot
  hold an image, so a prompt notes how many images it had, and the budget
  spends nothing on them.
- **Claude's own summary only while compaction is off.** While tree compaction
  is on for the session, the hook answers every main-session compaction, or
  skips it with the reason, a transcript that doesn't cover the live session
  included (below); if it ever cannot answer (the mod failed to load,
  the hook ran out of time), the `PreCompact` hook refuses Claude's own
  compaction with a message. Both follow the switch as it is now, not as it was
  at launch: once compaction is off for a running session (the plugin turned
  off, missing or broken, the harness turned off), its
  next `/compact` is Claude's own, at once and without a restart, with one
  notice saying why ("tree compaction is not on here …; Claude compacts this
  time"). Turn ends then say nothing, and the status line drops the item. A
  subagent's own compaction is always left to Claude. With the plugin off, or
  the harness opted out, at launch there is no guard and Claude compacts as
  usual.
- **"Summarize from here" and "Summarize up to here"**, in Claude's rewind list
  (Esc twice), are Claude's own summaries, so they follow the same switch. While
  tree compaction is on, Claude shows "Tree compaction is on, so Claude's own
  summaries are blocked. Use /compact, or turn tree compaction off to use this."
  (after words of its own), and the conversation stays as it was. Once it is off,
  they work at once. Tree compaction turned on again later compacts the messages
  they replaced, not Claude's summary of them.
- **Idle compaction.** Claude Code 2.1.299 and later can compact a conversation
  of 200K tokens or more that has sat idle for about 54 minutes, before its
  prompt cache expires (on by default from 2.1.314; before, Anthropic switched it
  on per account). It reaches the
  hook as an automatic compaction, so a session with tree compaction on gets a
  tree compaction then, building any trees still missing. `"idleCompaction":
  false` in Claude's settings, or its row in `/config`, turns it off; the plugin
  leaves it as Claude's settings have it.
- **A model Claude won't run** (one `harness.json`'s `models` leaves out, an
  effort the model doesn't take, as after those models changed) keeps compaction
  on: each compaction fails with the reason ("harnesses.claude.builder: model
  'sonnet': Model 'claude-sonnet-5-5' is not allowed by …; fix it, or turn tree
  compaction off for this harness to let it compact on its own"), automatic and
  idle ones included, and the guard refuses Claude's own. That is for agents
  already running. No agent starts, resumes or wakes with such a model: mv2
  refuses the launch with "Compaction fails until this is fixed: …", until you
  fix the model or turn compaction off. The `compaction` capability says it too.
  So do the settings' notes (`mv2 plugins info`, `mv2 plugins settings`, the
  Plugins screen and `mv2 doctor`: "harnesses.claude.builder: agents won't start
  and compactions fail: …"), and `mv2 compaction AGENT`, which exits
  1. The status line keeps the last count with "/compact
  failed" once one has. Claude retries an automatic compaction while the
  conversation stays over its limit, so an identical automatic failure is
  announced once in 10 minutes (each still fails). With compaction off for
  the harness its builder is never checked: Claude compacts, and nothing
  names the model. `mv2 plugins settings --set` refuses to write such a
  model, and any other change to that harness's builder settings while it is
  there, but can change every setting outside them meanwhile (its `enabled`,
  its schedule and the other harnesses').
- **An unusable settings file** (invalid in itself, as a key in the wrong place,
  or a pre-plugin `compaction.json` not converted yet) keeps agents from
  starting, resuming or waking. mv2 refuses the launch and says what to fix. Fix
  the file, or run `mv2 plugins disable compaction`, and start the agent again.
  The `compaction` capability and `mv2 doctor` ("Plugin compaction: its settings
  cannot be used: …") say it too. Settings that become unusable while an agent
  runs fail its compactions with the reason and the guard keeps refusing
  Claude's: it was launched with compaction on, so Claude's own compaction never
  runs in its place.
- **Background building.** The mod's `Stop` hook starts the builder with the time
  the turn ended, so the turn that just finished gets its tree at once. A turn
  end can be lost (a turn that ends in an error runs no `Stop` hook; a restart
  can interrupt one), so the session's start counts as a turn end too: every
  turn so far has ended, and the builder catches up on any left unbuilt.
  Claude writes a turn's last rows (its final reply and its `turn_duration`
  row) only after the `Stop` hooks ran, so the hook's helper starts a step of
  its own (`settle`) that waits up to 10 s for them, writes the status, and
  only then builds: a turn is built whole, never from its first rows. Statuses
  are written one at a time, and a `settle` that a newer turn end overtook
  writes nothing, so the newest count always stands. Both
  build only while background building is on. Claude waits for the `Stop` hook,
  and gives the helper 15 s, so the helper never reads the conversation, nor
  waits for a status being written: it records the turn end, starts `settle`
  and gives Claude the last status learned (a large transcript can take seconds
  to read); `settle` writes the status line once the turn is stored, and with
  compaction off the helper clears it (a status learned while it was still on
  doesn't write it back; one that lands in the instant the hook clears it is
  cleared again at the next turn end). If it ever doesn't finish, the
  notice says the turn-end update didn't; a builder it started runs on, the next
  turn end records every turn that has ended, and `/compact` builds whatever is
  still missing. A hot reload of the mod (its files changed) starts its state
  over: the hook awaits its builder call so a reload cannot cancel it, and reads
  the status again after one.
- **Status line.** The mod's status line (`statusline.json`'s `compaction` item)
  shows completed turns that have their tree out of all completed turns,
  `trees 51/52`, with `· building` while the background builder works, turns
  whose build failed, and a failed `/compact` (until a compaction succeeds,
  ours or, once tree compaction is off, Claude's own; while the
  agent's `compaction/` folder can't be written, where that would be stored,
  the line keeps what it already shows). A turn is completed once Claude
  has stored all its rows (its `turn_duration` row, or a later turn): the turn
  in progress never counts, nor one whose last rows are still being written.
  A turn of one leaf is its own tree; one with none needs none. "trees N/M"
  means the same in `mv2 compaction AGENT` (`trees`, `turns`) and on the
  dashboard's compaction screens. Whether a turn is complete is mv2's (its turns'
  `finished`). It is learned when the session starts, when a
  turn ends (again once its rows are stored), every 15 s while a builder runs,
  when the background builder is done, after each `/compact` and by
  `mv2 compaction AGENT` (the plugin's `status`
  helper action). A running `/compact` shows its progress in the same slot.
- **Merges** are v1's privileged CLI merges, run through mv2's one-shot run
  (plugin API 1.14, `harness.run_once`): one model reply, with no tools and
  nothing saved, using v1's newest system prompt and instruction. GOAT builds
  the context; mv2 writes it as a session Claude resumes, runs `claude -p`,
  and removes what it wrote. The first step's context is the turn's own rows,
  without thinking; later steps build it from the current frontier (the
  prompt, then one assistant message with each summary, text and tool exchange
  as text); both end with v1's context switch. A run uses the Claude login and
  config the agent's launches use, as mv2 recorded them, whoever starts the
  build (a shell or the dashboard); an agent launched before mv2 recorded
  them, until its next resume, builds only from its own session (its turn
  ends, `/compact`), which inherited what its launch used, and a build started
  elsewhere fails with mv2's reason. The models and efforts are checked
  against those Claude takes (`harness.check`) before any run, the model and
  the fallback model each on its own: one mv2's catalog lists with no efforts
  builds without one (`build.log` says so once per build), while a model Claude can't use there, or an effort a model
  offers others of, fails each compaction with mv2's reason (above); for the fallback model it is only noted, and a
  turn the model still refuses then fails instead. A refused merge
  is retried like any other failure (`turn_retries`), unchanged. Nothing of a
  run stays: mv2 removes its folders under `~/.multiverse/runs/` afterwards.
  Earlier versions ran
  `claude -p` themselves and could leave an empty folder per agent under
  `~/.claude/projects/`; those hold no files and can be deleted.
- **When a turn is refused.** During a compaction a refused turn shows two
  lines, never one per try: when the model first refuses it ("Sonnet 5.5's
  safeguards flagged the summary of turn 1,234 of 1,903. Trying again (up to 3
  times).") and the outcome. The outcome is the fallback model taking over, or
  the compaction failing with why the turn could not be summarized: no
  fallback, with the command that sets one; a fallback this universe doesn't
  allow, with where to allow it; or both models refusing it. Turns are counted
  as `trees N/M` counts them. Every try is in `build.log`. A turn that can't be
  summarized stops the compaction: it is never kept whole instead. In build logs of 2026-12, every refusal was the
  model's safeguards flagging the request, never the model's own refusal, and
  most turns were built on a later try with the same model.
- **History across compactions.** Claude keeps every row in the transcript and
  links each boundary to the conversation before it, so later compactions read
  the whole conversation as it was. GOAT reads it through mv2 (plugin API
  1.14): mv2's history read follows those links back from the newest row and
  labels every row. Claude's hook names only the live session's user and
  assistant messages, so what Claude stored after the last of them counts as
  live too: a `/multiverse inbox` run typed right before `/compact`, a message
  that arrived while the agent worked and that it hasn't answered yet. Right
  after a rewind, before a new prompt, the newest rows are the branch rewound
  away; GOAT then reads from where the live session is. Rows labelled
  compaction (the boundary, Claude's summary, every row an install wrote) are
  left out. Each install's record (`installed.jsonl`) is matched from the rows
  after its boundary, a row counting only when it is the message delivered
  there (its role, no origin, its text); from the first that isn't, nothing
  more is recorded. Every row a record names is left out as well,
  whatever mv2 labels it: a delivered command run reads as a command to mv2,
  and read back as a turn it would be installed again at every compaction.
  The records also give the dashboard's estimate. GOAT reads the
  turn list and the rows separately, in pages, and all of them are of one
  history, the one the first page read (its generation and tip), however much
  Claude stores meanwhile, its own compaction included. Only a change to the
  history itself (a rewrite, a `/clear`) makes the read start over, up to
  three times.
- **Turns.** Turns are mv2's: a prompt or a command row starts one, a command
  takes its own output, and every other row joins the running prompt turn (or
  the preamble before the first). So a reply after a mid-turn command, or a
  meta message Claude answers (a task notice), belongs to the prompt turn it
  happened in. Display-only commands (`/compact`, `/context`) and commands
  Claude ran locally (a system row, or a command after its caveat row, which
  mv2 may make the first row of the command's turn) are dropped turns;
  `/multiverse inbox` and `send` runs, and a typed command Claude may have
  taken as a prompt, are turns of their own. A
  turn is keyed by its prompt row's ID (before mv2 read transcripts, by its
  `promptId`; the first read after the change moves each cached tree and
  failure to its new ID, never over one already built, and not while a builder
  of either ID is at work).
- **A transcript missing part of the session.** When Claude's writes to the
  transcript fail for a while (permission denied, a full disk), it later stores
  a row whose parent it never stored, and the live session holds messages the
  transcript doesn't. Either one fails that compaction, `/compact` and automatic
  or idle compactions alike: "Claude's transcript is missing part of this
  conversation (a row it never stored before 2026-11-09 14:03 UTC, …)". Such a
  record stays that way, so the notice also says what lets the session compact
  again: a new conversation (`/clear`), or tree compaction turned off for the
  harness, which lets Claude compact it. Claude's summary then stands for what
  is missing: later tree compactions keep it whole, first, before the turns that
  are still stored, some of which it repeats. The same happens when the pane runs
  another Claude session than the one mv2 recorded for the agent (after an
  in-pane `/resume`): compaction can't read that session's record. Claude's own
  compaction never runs in its place while tree compaction is on.
- **Finding the transcript.** mv2 finds it, in the Claude home the agent's
  launches use (as mv2 recorded it, not the dashboard's or the plugin host's;
  without a record, only inside the agent's own session, as it inherited it).
  When mv2 can't tell where it is or what it holds (a folder that could hold
  it can't be read, say), the read fails and so does that compaction, with
  mv2's reason ("Claude's transcript can't be read: ..."); a row too large for
  mv2 to read (over 16 MiB) stops it too, since its turn can't be told whole.
  A refusal mv2 calls temporary is different: its reader never waits while
  any agent's session record is being written ("Native conversation
  ownership is updating; retry shortly"), and with many agents at work that
  happens often. A compaction (`/compact`, automatic or idle), the background
  builder and `mv2 compaction AGENT` read again, waiting a little longer each
  time (up to 2 s between tries), for up to 60 s, and fail with the reason
  only if mv2 still refuses then. A compaction Claude stops (Esc, or another
  hook answering first) stops waiting at once and is no failed `/compact`;
  one stopped because its hook ran out of time is, on the status line too
  (the hook records any failure it answers, as the helper records its own,
  for that attempt only: a newer compaction's outcome is never overwritten).
  A status refresh (after a compaction, or the hook's own) and the dashboard's
  compaction screen read once instead, and never wait for a status that is
  waiting out a busy moment; a refused or skipped refresh keeps the last counts
  on the status line, with "/compact failed" when one just failed.

### Limits

- **Claude's screen right after `/compact`.** Claude Code (checked on
  2.1.310) doesn't draw the tool calls of the turns GOAT installs: neither its
  screen nor its transcript view (ctrl+o) shows them, though the prompts and
  replies around them show. The agent still has them: they are in the
  conversation it continues from (asked without tools, an agent quoted the
  output of its last commands) and stored after the boundary, and resuming the
  agent redraws them. Claude's screen draws a tool result from a record the
  `session.compact` hook has no way to pass, so this is Claude's to fix.
- Token counts are v1's estimates: about four characters a token, images by
  their pixel size.
- **The estimate after a compaction is the conversation only.** Until the
  agent's next real response, mv2's own reading is still the last request from
  before the compaction (the rows an install stores carry no usage). So the
  dashboard's Context column is compaction's own where compaction is on: it
  shows `~N/window`, the installed turns at the estimate above, and the
  inspector says what it is. It leaves out what every request also carries
  (Claude's system prompt, tool and skill listings, CLAUDE.md, the re-announced
  reminders: about 45k tokens on a typical mv2 agent), and four characters a
  token undercounts, so it reads well below the next real request. At the next
  response, and for every agent without one of its compactions, the column
  shows mv2's measured value. `mv2 get-usage` always reports mv2's own reading.
  A view keeps mv2's column with `core:context`, or `"replace": false`.
- **Why no thinking.** A signed thinking block can only be delivered by keeping
  Claude's own row, which breaks resume (see above). And Claude records what
  the API did to each request: Opus 5.5 drops a thinking block whose preceding
  conversation changed (`thinking_dropped`, `prefix_binding_mismatch`), so
  thinking kept after a summarized turn would be dropped anyway, and an Opus
  merge never saw it either. Shown to Sonnet 5.5, a turn whose substance was
  mostly thinking was refused (`[reasoning_extraction]`). Tested with Claude
  Code 2.1.287 on 2026-10-01.
- Claude 2.1.287 links each parallel tool result to its own call, and only the
  last result stored continues the conversation, so the transcript reader takes
  every block of a response and every result answering its calls (v1's reader
  missed these).
- **Session-only scheduled tasks do not survive a resume.** Since Claude Code
  2.1.290, Claude's own compaction writes a `session_cron_carry` row listing
  the session's live, non-durable scheduled tasks (`CronCreate`, `/loop` with
  an interval, reminders) so that resuming the session restores them. When a
  hook supplies the compaction, Claude writes no such row, and a hook cannot
  return one (only messages). So after tree compaction those tasks keep firing
  in the running session but are gone once it is resumed (mv2 resumes agents,
  e.g. to wake a dormant one). Durable tasks, kept in
  `.claude/scheduled_tasks.json`, are unaffected. Fixing it needs Claude Code
  to write the row for hook-supplied compactions too.
- **Skills reserved for the user, after a mid-turn compaction.** Claude lets
  the model run a skill marked `disable-model-invocation` only when a user
  message of the current turn contains its `/name`. Claude 2.1.292 skips its
  own summary rows (`isCompactSummary`) in that check; the rows tree
  compaction installs cannot carry that flag and look like typed prompts. So
  if a compaction lands inside a turn and an earlier prompt contained
  `/name`, the model could start that skill unasked. A manual `/compact` runs
  between turns, so its rows are never checked; only Claude's automatic
  compaction (as the conversation nears its context window) or a
  prompt-too-long compaction runs mid-turn. Not confirmed live that the check
  covers the installed rows then. Fixing it needs Claude Code to let a hook mark its rows as compaction
  output.
- Claude Code's mod API is early access; this was built and tested on Claude
  Code 2.1.287.
