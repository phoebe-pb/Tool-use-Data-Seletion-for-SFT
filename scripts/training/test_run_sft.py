"""Launcher isolation tests without importing Torch or requiring a GPU."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.training.run_sft import Runner, parse_args


class RuntimeProbeTests(unittest.TestCase):
    def runner(self, root):
        return Runner(parse_args(['--selector', 'ours', '--budgets', '5', '--seeds', '0']),
                      root=root, python=sys.executable)

    def fake_runtime(self, root):
        # Simulate a runtime that owns a context until its process exits. The
        # child reports a different PID, as nvidia-smi may do in a container.
        directory = root / 'scripts/training'
        directory.mkdir(parents=True)
        (root / 'scripts/__init__.py').write_text('')
        (directory / '__init__.py').write_text('')
        (directory / 'run_sft.py').write_text('''
import atexit
import json
import os
from pathlib import Path

def parse_args(argv):
    return argv

def read_json(path):
    return json.loads(path.read_text())

def write_json(path, value):
    path.write_text(json.dumps(value))

class Runner:
    def __init__(self, args, root):
        self.root = Path(root)

    def runtime_check(self, cfg, runs):
        context = self.root / 'active_context'
        context.write_text(str(os.getpid()))
        atexit.register(context.unlink)
        print('runtime diagnostic on stdout')
        if cfg.get('fail'):
            raise RuntimeError('probe failed deliberately')
        return {'probe_pid': os.getpid(), 'config': cfg, 'runs': runs}
''')

    def test_probe_runs_in_child_and_context_is_gone_before_it_returns(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fake_runtime(root)
            runner = self.runner(root)
            cfg, runs = {'lora': {'r': 64}}, [{'domains': {'airline': 46, 'retail': 50}}]
            report = runner.isolated_runtime_check(cfg, runs)
            self.assertNotEqual(report['probe_pid'], os.getpid())
            self.assertEqual(report['config'], cfg)
            self.assertEqual(report['runs'], runs)
            self.assertFalse((root / 'active_context').exists())
            with patch.object(runner, 'command', return_value=SimpleNamespace(stdout='')):
                runner.idle_gpu()

    def test_child_failure_propagates_and_releases_context(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fake_runtime(root)
            with self.assertRaisesRegex(ValueError, 'probe failed deliberately'):
                self.runner(root).isolated_runtime_check({'fail': True}, [])
            self.assertFalse((root / 'active_context').exists())

    def test_missing_report_is_rejected(self):
        with TemporaryDirectory() as temporary:
            runner = self.runner(temporary)
            with patch.object(runner, 'command', return_value=SimpleNamespace(returncode=0, stdout='')), \
                    self.assertRaisesRegex(ValueError, 'did not produce its report'):
                runner.isolated_runtime_check({}, [])

    def test_real_foreign_gpu_process_is_still_rejected(self):
        with TemporaryDirectory() as temporary:
            runner = self.runner(temporary)
            with patch.object(runner, 'command', return_value=SimpleNamespace(stdout='461597\n')), \
                    patch('scripts.training.run_sft.os.getpid', return_value=123), \
                    self.assertRaisesRegex(ValueError, 'GPU compute processes exist'):
                runner.idle_gpu()

    def test_nvidia_smi_failure_is_not_treated_as_idle(self):
        with TemporaryDirectory() as temporary:
            runner = self.runner(temporary)
            with patch.object(runner, 'command', side_effect=subprocess.CalledProcessError(1, 'nvidia-smi')), \
                    self.assertRaises(subprocess.CalledProcessError):
                runner.idle_gpu()

    def test_preflight_uses_isolated_probe_without_parent_runtime_initialization(self):
        with TemporaryDirectory() as temporary:
            runner = self.runner(temporary)
            report = {'config': {}, 'runs': [{'run_name': '5pct_seed0'}]}
            events = []
            with patch.object(runner, 'completed', return_value=None), \
                    patch.object(runner, 'idle_gpu', side_effect=lambda: events.append('idle')), \
                    patch.object(runner, 'runtime_check', side_effect=AssertionError('parent created a context')), \
                    patch.object(runner, 'isolated_runtime_check', side_effect=lambda *args: events.append('probe') or {'adapter_bytes': 1}), \
                    patch('scripts.training.run_sft.shutil.disk_usage', return_value=SimpleNamespace(free=100 * 2**30)):
                self.assertEqual(runner.preflight(report), {'5pct_seed0': None})
            self.assertEqual(events, ['idle', 'probe'])
            self.assertEqual(report['completed'], {'5pct_seed0': False})


if __name__ == '__main__':
    unittest.main()
