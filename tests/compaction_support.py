"""What GOAT's tests share: where mv2 is, and the compaction plugin under test.

The tests run against mv2: the checkout that holds this repository as its
plugins/compaction submodule, else the multiverse package installed here. They
always test this directory's plugin: MV2_PLUGIN_PATH comes before every other
plugin source, so another copy named compaction (bundled, installed) is never
the one loaded.
"""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

PLUGIN = Path(__file__).resolve().parents[1]
# The mv2 checkout this repository is a submodule of (plugins/compaction), when it is one.
CHECKOUT = PLUGIN.parents[1] if (PLUGIN.parents[1] / 'src' / 'multiverse').is_dir() else None
if CHECKOUT is not None:
    # The checkout's own mv2, the one its commit pins this plugin with, comes first.
    if str(CHECKOUT / 'src') not in sys.path:
        sys.path.insert(0, str(CHECKOUT / 'src'))
    # Its tests and examples hold the dashboard fakes the screen tests reuse. They go last, so a module of
    # theirs never shadows one of these tests.
    for path in (CHECKOUT / 'tests', CHECKOUT / 'examples'):
        if str(path) not in sys.path:
            sys.path.append(str(path))

from multiverse.plugins.testing import CLEARED, plugin_module  # noqa: E402
from multiverse.universe import templates  # noqa: E402


def configure(root, value):
    """Set compaction up as a converted universe has it: plugins.json's switch and plugin-settings/compaction.json.

    A pre-plugin style value's top-level `enabled` becomes the switch, as `mv2 plugins migrate` makes it.
    """
    from multiverse.plugins import config as plugins_config
    from multiverse.store import write
    value = dict(value)
    plugins_config.set_enabled(root, 'compaction', bool(value.pop('enabled', True)))
    value.pop('schema', None)
    write(Path(root) / 'plugin-settings' / 'compaction.json', {'schema': 2, **value})


def plugin_path():
    """The environment that makes mv2 find this plugin first."""
    return {'MV2_PLUGIN_PATH': str(PLUGIN)}


_modules = {}


def compaction(name):
    """A module of this plugin, as mv2 loads it (testing.plugin_module, API 1.9).

    Every module is imported on the first call and kept. In mv2's suite other tests reset mv2's plugin loader
    (PluginTestCase does in each setUp), after which a new load is a fresh copy whose classes are not the ones
    these tests imported at module level, and a Node from one copy fails the other's isinstance checks.
    """
    if not _modules:
        for path in sorted(PLUGIN.glob('*.py')) + sorted(PLUGIN.glob('engine/**/*.py')) + sorted(PLUGIN.glob('sources/**/*.py')):
            parts = list(path.relative_to(PLUGIN).with_suffix('').parts)
            if parts[-1] == '__init__':
                parts.pop()
            if parts:
                _modules['.'.join(parts)] = plugin_module(PLUGIN, '.'.join(parts))
    return _modules[name]


def unswitched(root):
    """Take compaction's switch out of plugins.json, as in a universe that never set it (before converting)."""
    from multiverse.store import read, write
    path = Path(root) / 'plugins.json'
    data = read(path)
    data.get('enabled', {}).pop('compaction', None)
    write(path, data)

class BaseTest(unittest.TestCase):
    """A universe of its own in a temporary directory, with this plugin found first, no agent's MV2_* variables,
    and a HOME of its own, so nothing a test reaches (plugin discovery's cache, say) writes the real ~/.multiverse."""

    def setUp(self):
        super().setUp()
        self.temp = tempfile.TemporaryDirectory(prefix='mv2-compaction-test-', dir='/tmp')
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name).resolve()
        (self.work / 'home').mkdir()
        environment = {key: value for key, value in os.environ.items() if key not in CLEARED}
        environment['HOME'] = str(self.work / 'home')
        patcher = mock.patch.dict(os.environ, {**environment, **plugin_path()}, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.root = templates.create(self.work / '.multiverse', 'test', workdir=self.work)
        # Compaction is on, as wherever a real build or install runs: a plugin that is off has no access there.
        from multiverse.plugins import config as plugins_config
        plugins_config.set_enabled(self.root, 'compaction', True)
