"""The compaction screens: pure edit logic, then the dashboard flow against a fake backend."""
import asyncio
import copy
import inspect
import unittest
from unittest.mock import patch

from compaction_support import CHECKOUT, compaction
if CHECKOUT is None:
    raise unittest.SkipTest("the dashboard tests reuse an mv2 checkout's fakes: run them with this repository "
                            "as an mv2 checkout's plugins/compaction")
from textual.widgets import DataTable, Static
from multiverse.ui.plugins_screen import PluginsScreen
from multiverse.ui.tree import group_key
from multiverse.ui.app import MultiverseApp
from tui_demo import DemoBackend
from test_tui_plugins import FakeService

# The screens are this plugin's, as mv2 loads it.
screens = compaction("screens")
AgentScreen, CompactionScreen, apply_changes, sections = (screens.AgentScreen, screens.CompactionScreen,
                                                           screens.apply_changes, screens.sections)

FILE = {"schema": 1, "enabled": False,
        "default": {"scheduler": "last_k_raw", "k": 2, "budget": 0, "image_mode": "budget_fit"},
        "harnesses": {"claude": {"builder": {"model": "sonnet", "effort": "medium", "claude_max_retries": 3,
                                             "rate_limit": {"retries": 10, "wait_seconds": {"first": 20, "multiplier": 2, "max": 300}}}}}}
SCHEDULERS = {'last_k_raw': ['k'], 'proportional': [], 'uniform': [], 'recency_boosted': ['recency_ratio', 'recency_half_life']}


def overview(file, problem=None, agents=()):
    return {"universe": "/demo", "path": "/demo/compaction.json", "exists": True, "problem": problem, "file": copy.deepcopy(file),
            "enabled": bool(file.get("enabled")), "default": {"scheduler": "last_k_raw", "budget": 0, "k": 2},
            "harnesses": [{"name": "claude", "supported": True, "enabled": False,
                           "default": {"scheduler": "last_k_raw", "budget": 0, "k": 2}, "builder": {},
                           "defaults": {"model": "sonnet", "fallback_model": None, "effort": "medium",
                                        "claude_max_retries": 3},
                           "options": ["claude_max_retries"], "problem": None}],
            "agents": list(agents), "schedulers": SCHEDULERS, "image_modes": ["budget_fit", "keep_all", "drop_all"]}


def changed(file, *edits):
    """`file` with each (path, value) of `edits` set, its missing objects made."""
    file = copy.deepcopy(file)
    for path, value in edits:
        place = file
        for key in path[:-1]:
            place = place.setdefault(key, {})
        place[path[-1]] = value
    return file


class FakeBackend(DemoBackend):
    demo = False

    def __init__(self):
        super().__init__()
        self.file = copy.deepcopy(FILE)
        self.problem, self.unknown = None, []
        self.saved, self.previews, self.schedulers = [], [], []
        self.error = None
        self.agent = {"id": "a1", "name": "reviewer", "harness": "claude", "live": "alive",
                      "scheduler": {"scheduler": "last_k_raw", "budget": 0, "k": 2}, "scheduler_from": "universe",
                      "trees": 3, "turns": 4, "activity": "building", "failed_turns": 1, "last_error": "refused"}

    def compaction_overview(self, root):
        return {**overview(self.file, self.problem, [self.agent]), "unknown": list(self.unknown)}

    def save_compaction(self, root, file):
        if self.error:
            raise ValueError(self.error)
        self.saved.append(copy.deepcopy(file))
        self.file = copy.deepcopy(file)
        return overview(self.file)

    def compaction_agent(self, root, agent_id, **kwargs):
        self.previews.append(kwargs)
        if "scheduler" in kwargs:
            scheduler = kwargs["scheduler"]
            own, source = scheduler or {"scheduler": "last_k_raw", "budget": 0, "k": 2}, "agent" if scheduler else "universe"
        else:
            scheduler, own, source = self.agent["scheduler"], self.agent["scheduler"], self.agent["scheduler_from"]
        return {**self.agent, "enabled": True, "unavailable": None, "scheduler": own,
                "scheduler_from": source, "default": {"scheduler": "last_k_raw", "budget": 0, "k": 2},
                "recent_errors": self.agent.get("recent_errors", ["refused"]),
                "plan": [{"turn": "5d1c3a4e-1111-4222-8333-444455556666", "prompt": "Fix the bug", "leaves": 12,
                          "tokens": 82000, "omitted": 0, "share": 40000, "raw": False, "needs_tree": True,
                          "has_tree": False, "prompt_images": 0},
                         {"turn": "9e2b7c1f-aaaa-4bbb-8ccc-ddddeeeeffff", "prompt": "Now ship it", "leaves": 3,
                          "tokens": 900, "omitted": 0, "share": 900, "raw": True, "needs_tree": False,
                          "has_tree": False, "prompt_images": 0}],
                "summary": {"turns": 2, "summarized": 1, "trees_missing": 1, "dropped_turns": 0, "tokens_before": 82900,
                            "tokens_after": 20000 + (scheduler or {}).get("budget", 0), "after_partial": True}}

    def set_compaction_scheduler(self, root, agent_id, scheduler):
        if self.error:
            raise ValueError(self.error)
        self.schedulers.append(scheduler)
        return self.agent


class EditLogicTests(unittest.TestCase):
    def edit(self, file=FILE, **changes):
        fields = [item for _, items in sections(overview(file)) for item in items]
        values = {item.key: item.initial for item in fields}
        for key, value in changes.items():
            self.assertIn(key.replace("__", "."), values)
            values[key.replace("__", ".")] = value
        return apply_changes(file, fields, values)

    def test_a_save_writes_back_only_the_edited_fields(self):
        """The form writes the file back with only the edits (no defaults written in, emptied objects pruned, the
        parameters a new scheduler or a following harness does not take dropped); anything more freezes values the
        person never set."""
        builder = ("harnesses", "claude", "builder")
        own = {"harnesses": {"claude": {"default": {"scheduler": "uniform", "budget": 9}, "enabled": False}}}
        retries = {"harnesses": {"claude": {"builder": {"claude_max_retries": 7}}}}
        wait = {"harnesses": {"claude": {"enabled": True, "builder": {"rate_limit": {"wait_seconds": {"max": 90.5}}}}}}
        shared = {"budget": 0, "image_mode": "budget_fit"}
        edited = copy.deepcopy(FILE)
        edited["default"]["k"] = 5
        del edited["harnesses"]["claude"]["builder"]["effort"]
        cases = [("untouched", FILE, {}, FILE), ("untouched, empty", {}, {}, {}),
                 ("untouched, a key the form does not show", {"enabled": True}, {}, {"enabled": True}),
                 ("one field edited, one cleared", FILE, {"shared__k": "5", "claude__builder__effort": ""}, edited),
                 ("a new key", {}, {"claude__builder__claude_max_retries": "7"}, retries),
                 ("cleared again, its emptied objects pruned", retries,
                  {"claude__builder__claude_max_retries": ""}, {}),
                 ("new keys deep down", {},
                  {"claude__enabled": True, "claude.builder.rate_limit.wait_seconds.max": "90.5"}, wait),
                 ("a scheduler without k", FILE, {"shared__scheduler": "proportional"},
                  changed(FILE, (("default",), {"scheduler": "proportional", **shared}))),
                 ("a scheduler with its own parameter", FILE,
                  {"shared__scheduler": "recency_boosted", "shared__recency_ratio": "4"},
                  changed(FILE, (("default",), {"scheduler": "recency_boosted", **shared, "recency_ratio": 4}))),
                 ("a harness scheduler of its own", FILE,
                  {"claude__default__mode": "own", "claude__default__budget": "500"},
                  changed(FILE, (("harnesses", "claude", "default"), {"budget": 500}))),
                 ("the harness following the universe again", own,
                  {"claude__default__mode": None, "claude__default__budget": "1"},
                  {"harnesses": {"claude": {"enabled": False}}}),
                 ("its own scheduler edited", own, {"claude__default__budget": "10"},
                  {"harnesses": {"claude": {"default": {"scheduler": "uniform", "budget": 10}, "enabled": False}}}),
                 ("null and boolean choices", FILE, {"claude__builder__fallback_model": "null",
                                                     "claude__builder__background": False, "claude__enabled": False},
                  changed(FILE, (builder + ("fallback_model",), None), (builder + ("background",), False),
                          (("harnesses", "claude", "enabled"), False)))]
        for name, file, changes, expected in cases:
            with self.subTest(name):
                new = self.edit(file, **changes)
                self.assertEqual(new, expected)
                if name == "null and boolean choices":  # booleans, not 0 or "false"
                    self.assertIs(new["harnesses"]["claude"]["builder"]["background"], False)
                    self.assertIs(new["harnesses"]["claude"]["enabled"], False)


class ScreenClassTests(unittest.TestCase):
    def test_the_screens_keep_textuals_visible_property(self):
        """04ff054: a row hook named `visible` replaced Textual's property on the settings screens and still worked,
        only because a bound method is truthy; hiding a screen then broke its next edit."""
        for screen in (CompactionScreen, AgentScreen):
            with self.subTest(screen=screen.__name__):
                self.assertIsInstance(inspect.getattr_static(screen, "visible"), property)


class CompactionPluginService(FakeService):
    """The compaction plugin, whose settings screen is CompactionScreen: reached with P, then Configure."""

    def __init__(self):
        super().__init__()
        settings = {"path": "compaction.json", "source": "file", "problem": None, "schema": None, "values": {},
                    "screen": "screens:CompactionScreen"}
        self.items = [dict(self.items[0], name="compaction", settings=settings)]

    def on_here(self, root):
        return {"compaction"}

    def settings_screen(self, root, name, reference):
        return CompactionScreen


class BackendData:
    """The screens' data (overview, save_settings, agent_view, set_scheduler), from the test's fake backend."""

    def __init__(self, backend):
        self.backend = backend

    def overview(self, root):
        return self.backend.compaction_overview(root)

    def save_settings(self, root, value):
        return self.backend.save_compaction(root, value)

    def agent_view(self, root, *, agent, **preview):
        return self.backend.compaction_agent(root, agent, **preview)

    def set_scheduler(self, root, *, agent, scheduler):
        return self.backend.set_compaction_scheduler(root, agent, scheduler)


class CompactionScreenTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.backend = FakeBackend()
        self.enterContext(patch.object(screens.SchedulerScreen, "data", BackendData(self.backend)))
        self.app = MultiverseApp(self.backend.root, self.backend, refresh_interval=0, plugin_service=CompactionPluginService())

    async def open_settings(self, pilot):
        """What a person does: P for the Plugins screen, then Configure on the compaction plugin."""
        await self.until(pilot, lambda: self.app.snapshot is not None and self.app.visible_rows, "the dashboard")
        await pilot.press("P")
        await self.until(pilot, lambda: isinstance(self.app.screen, PluginsScreen)
                         and self.app.screen.query_one("#plugins-table", DataTable).row_count == 1, "the Plugins screen")
        await pilot.press("enter")
        await self.until(pilot, lambda: isinstance(self.app.screen, CompactionScreen), "the compaction screen")

    async def settle(self, pilot):
        for _ in range(3):
            await pilot.pause(0.05)
            await self.app.workers.wait_for_complete()
        await pilot.pause(0.05)

    async def until(self, pilot, check, what, timeout=8.0):
        """Wait for `check()` to hold, so a slow machine only makes a test slower, never wrong."""
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            await self.app.workers.wait_for_complete()
            try:
                if check():
                    return
            except Exception:  # a widget not mounted yet
                pass
            if asyncio.get_running_loop().time() > deadline:
                self.fail(f"timed out waiting for {what}")
            await pilot.pause(0.02)

    def shown(self, screen, selector=".cerror"):
        return str(screen.query_one(selector, Static).render())

    async def open(self, pilot):
        await self.settle(pilot)
        await self.open_settings(pilot)
        await self.settle(pilot)
        return self.app.screen

    async def open_agent(self, pilot, screen):
        """Enter on the compaction screen's one agent, once its screen has its detail."""
        screen.query_one("#compaction-agents", DataTable).focus()
        await pilot.press("enter")
        await self.until(pilot, lambda: isinstance(self.app.screen, AgentScreen) and self.app.screen.detail is not None,
                         "the agent screen")
        await self.settle(pilot)
        return self.app.screen

    def widget(self, screen, key):
        return screen.widgets[key]

    async def test_save_sends_only_the_edits_and_a_rejected_save_stays_open(self):
        """The widgets' values reach the backend as only the edits and the screen closes; a rejected save stays open
        with its error and escape discards, since closing on a rejected save would read as saved."""
        self.backend.unknown = ["/demo/compaction.json: unknown setting colour: ignored (a typo?)"]
        async with self.app.run_test(size=(100, 40)) as pilot:
            screen = await self.open(pilot)
            warnings = " ".join(str(line.render()) for line in screen.query(".cwarn"))
            self.assertIn("unknown setting colour", warnings)  # named, never a refusal
            self.widget(screen, "shared.k").value = "9"
            self.backend.error = "effort must be one of low, medium"
            await pilot.press("ctrl+enter")
            await self.settle(pilot)
            self.assertIs(self.app.screen, screen)
            self.assertIn("effort must be one of", self.shown(screen))
            self.assertEqual(self.backend.saved, [])
            await pilot.press("escape")
            await self.settle(pilot)
            self.assertIsInstance(self.app.screen, PluginsScreen)  # back where it was opened from, nothing saved
            self.assertEqual(self.backend.saved, [])
            self.backend.error = None
            await pilot.press("enter")
            await self.until(pilot, lambda: isinstance(self.app.screen, CompactionScreen),
                             "the compaction screen again")
            await self.settle(pilot)
            screen = self.app.screen
            self.widget(screen, "shared.k").value = "4"
            self.widget(screen, "claude.builder.effort").value = ""
            await pilot.press("ctrl+enter")
            await self.settle(pilot)
            expected = copy.deepcopy(FILE)
            expected["default"]["k"] = 4
            del expected["harnesses"]["claude"]["builder"]["effort"]
            self.assertEqual(self.backend.saved, [expected])
            self.assertIsInstance(self.app.screen, PluginsScreen)
            await pilot.press("escape")
            await self.until(pilot, lambda: "saved" in str(self.app.query_one("#status", Static).render()), "the status line")

    async def test_a_fields_help_is_drawn_under_it_once(self):
        """The explanations that don't fit a label (the fallback's null and false, a harness setting applying at the
        next launch) live in help lines, which FieldScreen doesn't draw: without them they silently vanish."""
        shown = self.backend.compaction_overview

        def with_codex(root):
            found = shown(root)
            found["harnesses"].append({"name": "codex", "supported": True, "enabled": False, "opt_in": True,
                                       "default": {"scheduler": "last_k_raw", "budget": 0, "k": 2}, "builder": {},
                                       "defaults": {}, "options": [], "problem": None,
                                       "settings": {"trigger_percent": {"value": 65, "default": 65}}})
            return found
        self.enterContext(patch.object(self.backend, "compaction_overview", with_codex))
        async with self.app.run_test(size=(100, 40)) as pilot:
            screen = await self.open(pilot)
            lines = [str(line.render()) for line in screen.query(".fhelp")]
            for text, count in (("Applies at the agent's next launch.", 1),
                                ("null: the harness's default backup; false: none", 2)):  # claude's and codex's
                self.assertEqual(lines.count(text), count, lines)
            with patch.object(screen, "applies", lambda item, values: item.key != "codex.trigger_percent"):
                screen.refresh_rows()  # a field that stops applying takes its help line with it
                self.assertEqual((screen.rows["codex.trigger_percent"].display,
                                  screen.helps["codex.trigger_percent"].display), (False, False))

    async def test_targets_the_selected_scope(self):
        """With a subverse selected, every overview the screen asks for is that subverse's; the root's settings shown
        (and saved) instead would be believed to be the subverse's."""
        calls = []
        original = self.backend.compaction_overview
        self.backend.compaction_overview = lambda root: (calls.append(root), original(root))[1]
        async with self.app.run_test(size=(100, 40)) as pilot:
            await self.settle(pilot)
            review = self.backend.root / "subverses/pr-review"
            self.app.select_key(group_key(review))
            await self.open_settings(pilot)
            # Wait for the first overview, not a fixed pause; the screen asks again every 3 s while open, so under
            # load there can be more than one call by now: each must target the selected scope.
            await self.until(pilot, lambda: bool(calls), "the screen's overview of the selected scope")
            self.assertEqual(set(calls), {review})
            self.assertEqual(self.app.screen.scope_name, "pr-review")

    async def test_agent_screen_previews_while_editing_and_saves_or_drops_its_own_scheduler(self):
        """Previews follow the edits and never save, ctrl+enter saves the agent's own scheduler, and following the
        harness again drops it; a preview that saved, or a follow that kept the old scheduler, is believed on screen."""
        async with self.app.run_test(size=(100, 40)) as pilot:
            screen = await self.open(pilot)
            agent = await self.open_agent(pilot, screen)
            plan = agent.query_one("#plan", DataTable)
            self.assertEqual(plan.row_count, 2)
            self.assertEqual([plan.get_row_at(i)[0] for i in range(2)], ["1", "2"],
                             "f6a5304: turns are numbered by position, as failed turns' reasons number them")
            self.widget(agent, "agent.mode").action_step(1)
            self.widget(agent, "agent.budget").value = "5000"
            want = {"scheduler": "last_k_raw", "budget": 5000, "k": 2}
            await self.until(pilot, lambda: self.backend.previews[-1].get("scheduler") == want
                             and "25k" in self.shown(agent, "#plan-summary"), "the preview of the edited scheduler")
            self.assertEqual((self.backend.saved, self.backend.schedulers), ([], []))
            await pilot.press("ctrl+enter")
            await self.until(pilot, lambda: self.app.screen is screen, "the agent screen to close after saving")
            self.assertEqual(self.backend.schedulers, [want])
            # With a scheduler of its own, following the harness again drops it.
            self.backend.agent = {**self.backend.agent, "scheduler": {"scheduler": "uniform", "budget": 100},
                                  "scheduler_from": "agent"}
            agent = await self.open_agent(pilot, screen)
            self.assertEqual(self.widget(agent, "agent.mode").value, "own")
            self.widget(agent, "agent.mode").action_step(1)
            await pilot.press("ctrl+enter")
            await self.until(pilot, lambda: self.backend.schedulers == [want, None],
                             "the agent to return to the default")

    async def test_screens_follow_the_build_and_show_errors_only_while_a_turn_is_failed(self):
        """Open screens refresh their counts and show the failed turns' reasons, and no error once no turn is failed;
        stale numbers or a stale error look plausible, and a missing reason leaves the person guessing."""
        self.backend.agent = {**self.backend.agent, "failed_turns": 2, "recent_errors": [{"message": "old noise"}],
                              "failures": ["turn 7: the model refused this merge", "turn 9: unexpected error: boom"]}
        async with self.app.run_test(size=(100, 40)) as pilot:
            screen = await self.open(pilot)
            self.backend.agent = {**self.backend.agent, "trees": 56, "turns": 58}
            screen.tick()
            await self.until(pilot, lambda: screen.query_one("#compaction-agents", DataTable).get_row_at(0)[3] == "56/58",
                             "the refreshed agents table")
            agent = await self.open_agent(pilot, screen)
            status = self.shown(agent, "#agent-status")
            self.assertIn("Error: turn 7: the model refused this merge", status)
            self.assertIn("Error: turn 9: unexpected error: boom", status)
            self.assertNotIn("old noise", status)
            # The retries worked: nothing failed any more, so a stale error must not show.
            self.backend.agent = {**self.backend.agent, "trees": 57, "failed_turns": 0, "failures": [],
                                  "last_error": "turn 3 refused", "recent_errors": [{"message": "turn 3 refused"}]}
            before = len(self.backend.previews)
            agent.tick()
            await self.until(pilot, lambda: len(self.backend.previews) > before
                             and "trees 57/58" in self.shown(agent, "#agent-status")
                             and "Error" not in self.shown(agent, "#agent-status"), "the refreshed status")
            self.assertNotIn("refused", self.shown(agent, "#agent-status"))

    async def test_a_finishing_preview_never_clears_a_save_error(self):
        """c829d88: a preview finishing after a rejected save cleared its error, so the save looked done; the screen
        also stays open on it."""
        async with self.app.run_test(size=(100, 40)) as pilot:
            screen = await self.open(pilot)
            agent = await self.open_agent(pilot, screen)
            self.widget(agent, "agent.mode").action_step(1)
            self.backend.error = "budget must be a whole number of at least 0"
            await pilot.press("ctrl+enter")
            await self.until(pilot, lambda: "budget must be" in self.shown(agent), "the save error")
            self.assertIs(self.app.screen, agent)
            # Previews that were pending, or that run now, must leave the error alone.
            before = len(self.backend.previews)
            agent.start_preview()
            agent.tick()
            await self.until(pilot, lambda: len(self.backend.previews) > before and not agent.previewing, "a preview to finish")
            await pilot.pause(0.5)
            self.assertIn("budget must be", self.shown(agent))
            self.assertIs(self.app.screen, agent)


if __name__ == "__main__":
    unittest.main()
