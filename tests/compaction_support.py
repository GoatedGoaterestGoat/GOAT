"""What GOAT's tests share: where mv2 is, and the compaction plugin under test.

The tests run against mv2: the checkout that holds this repository as its
plugins/compaction submodule, else the multiverse package installed here. They
always test this directory's plugin: MV2_PLUGIN_PATH comes before every other
plugin source, so another copy named compaction (bundled, installed) is never
the one loaded.
"""
import importlib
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

from multiverse.plugins import entry as plugin_entry, loader as plugin_loader  # noqa: E402
from multiverse.plugins.testing import CLEARED  # noqa: E402
from multiverse.universe import templates  # noqa: E402


def plugin_path():
    """The environment that makes mv2 find this plugin first."""
    return {'MV2_PLUGIN_PATH': str(PLUGIN)}


def compaction(name):
    """A module of this plugin, as mv2 loads it (one copy per process)."""
    with mock.patch.dict(os.environ, plugin_path()):
        found = plugin_entry(None, 'compaction')
    if Path(found.directory).resolve() != PLUGIN:
        raise RuntimeError(f'mv2 found compaction at {found.directory}, not {PLUGIN}')
    package = plugin_loader.load(found, off=True).package
    return importlib.import_module(f'{package}.{name}')


class BaseTest(unittest.TestCase):
    """A universe of its own in a temporary directory, with this plugin found first and no agent's MV2_* variables."""

    def setUp(self):
        super().setUp()
        self.temp = tempfile.TemporaryDirectory(prefix='mv2-compaction-test-', dir='/tmp')
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name).resolve()
        environment = {key: value for key, value in os.environ.items() if key not in CLEARED}
        patcher = mock.patch.dict(os.environ, {**environment, **plugin_path()}, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.root = templates.create(self.work / '.multiverse', 'test', workdir=self.work)
