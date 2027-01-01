# GOAT: tree compaction for mv2

The `compaction` plugin for [Multiverse 2.0](https://github.com/GoatedGoaterestGoat/multiverse) (mv2).
When an agent's context fills, mv2 answers the harness's own compaction with a
compacted conversation built from per-turn summary trees, in place of the
harness's single summary. Claude Code uses its live compaction hook.
Codex requires an explicitly enabled harness and a launch that mv2 can
protect through a checkpoint and restart.
[docs/compaction.md](docs/compaction.md) explains the algorithm, the settings and
the limits.

## The name

GOAT stands for **Gated cOntext Adaptive Tree**:

- **Gated**: compaction is gated by turn boundaries. Each turn gets a summary
  tree of its own, and a tree never merges parts of two turns. Across turns,
  only whole turns are summarized: in a long conversation the oldest turns, 100
  at a time, then ten of those summaries at a time, and so on (span summaries).
- **Adaptive**: how far each turn is compacted adapts to the token budget it is
  given. Its tree is opened from the top summary down until its share of the
  budget is used.
- **Tree**: each turn's summary tree, built bottom-up by merging neighbouring
  parts of the turn into summaries.

## Using it

- **With an mv2 checkout** (the usual way): this repository is mv2's
  `plugins/compaction` submodule. Run `mv2 plugins install compaction`, or
  `git submodule update --init plugins/compaction`, then turn it on for a
  universe in `plugins.json` (or from the dashboard: `P`, then compaction).
  mv2's commit pins the plugin's, and `mv2 update` moves it with the checkout.
- **With mv2 installed by pip**: `pip install` this repository next to it; mv2
  finds it through the `multiverse.plugins` entry point.

While this repository has no hosted copy, the submodule's URL is a local path.
Current Git refuses local submodule URLs by default, so initialize it with
`git -c protocol.file.allow=always submodule update --init plugins/compaction`.

It needs mv2 with plugin API 1.30 or later; mv2 refuses it with a reason otherwise.

## Layout

| Path | What it is |
| --- | --- |
| `plugin.json`, `plugin.py` | The manifest and `register()`, which wires everything to mv2 |
| `engine/` | The harness-independent algorithm: settings, schedulers, trees, building, compacting, the helper actions |
| `sources/claude/` | Claude Code's source: its turns from mv2's transcript read, the context of each merge mv2 runs, rendering the compacted conversation |
| `sources/normalized/` | Builds and renders from mv2's normalized turns |
| `sources/codex.py` | Codex builder settings and model checks |
| `claude/` | The Claude plugin directory mv2 loads into each Claude session: the `session.compact` hook, progress and the status-line triggers |
| `command.py`, `screens.py` | `mv2 compaction` and the settings screens under the dashboard's `P` |
| `defaults/settings.json` | The settings defaults (`plugin-settings/compaction.json` in a universe) |

The plugin reaches mv2 only through `multiverse.plugins.api` and
`multiverse.plugins.ui`.

## Tests

The tests run against mv2 (plugin API 1.30 or later, as the plugin itself needs): the
enclosing checkout when this is its submodule, else the `multiverse` package
installed in the environment.

```sh
python -m unittest discover -s tests          # Python (the dashboard tests need an mv2 checkout)
cd claude && claude plugin test .             # the Claude directory
```

mv2's own suite also runs these tests when the submodule is initialized.

## History

This repository was split out of mv2 with its history (`git filter-repo` over the
plugin's current and earlier paths), so `git log` and `git blame` still explain
the code from its first commit in mv2.
