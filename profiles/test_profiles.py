import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import launch


class ProfileTests(unittest.TestCase):
    def test_plans_from_normal_entry_point(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            server = folder / 'server'
            server.write_text('#!/bin/sh\nexit 99\n')
            server.chmod(0o700)
            for name in launch.PROFILES:
                spec = launch.load_profile(name)
                argv = [sys.executable, str(launch.HERE / 'launch.py'), name,
                        '--server', str(server), '--devices', '7,3' if name == 'qwen131k' else '7',
                        '--port', '23456', '--library-dir', str(folder)]
                for key in spec['artifacts']:
                    artifact = folder / ('sample ' + key)
                    artifact.write_bytes(b'fixture')
                    argv.extend(['--' + key, str(artifact)])
                if name == 'qwen131k':
                    argv.extend(['--log', str(folder / 'native.log')])
                result = json.loads(subprocess.check_output(argv, text=True))
                cmd = result['command']
                self.assertEqual(cmd[0], str(server.resolve()))
                self.assertEqual(cmd[cmd.index('--host') + 1], '127.0.0.1')
                self.assertEqual(cmd[cmd.index('--port') + 1], '23456')
                self.assertTrue(all('{' not in item and '}' not in item for item in cmd))
                self.assertIn('--no-host', cmd)
                self.assertFalse((folder / 'native.log').exists())
                env = result['environment_overrides']
                if name == 'qwen131k':
                    self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '7,3')
                    self.assertEqual(cmd[cmd.index('--parallel') + 1], '2')
                    self.assertEqual(cmd[cmd.index('--kv-unified-per-slot') + 1], '131072')
                    self.assertEqual(cmd[cmd.index('--ctx-size') + 1], '147456')
                    self.assertEqual(cmd[cmd.index('--spec-draft-device') + 1], 'CUDA1')
                    self.assertEqual(cmd[cmd.index('--mmproj-device') + 1], 'CUDA1')
                    self.assertEqual(cmd[cmd.index('--spec-draft-n-max') + 1], '5')
                    self.assertEqual(len([k for k in env if k.startswith('QWEN38_')]), 8)
                else:
                    self.assertEqual(cmd[cmd.index('-np') + 1], '1')
                    self.assertEqual(cmd[cmd.index('-c') + 1], '98304')
                    self.assertEqual(cmd[cmd.index('--spec-type') + 1], 'ngram-cache')
                    self.assertEqual(cmd[cmd.index('--spec-draft-n-max') + 1], '2')

    @patch('launch.nvidia_rows')
    def test_busy_or_mistyped_devices_are_rejected(self, rows):
        inventory = [['4', 'test-primary', '7.0'], ['1', 'test-aux', '8.6']]
        rows.side_effect = [inventory, [['test-primary', '42']]]
        with self.assertRaisesRegex(ValueError, 'compute client'):
            launch.idle_devices(['4', '1'], ['7.0', '8.6'])
        rows.side_effect = [inventory]
        with self.assertRaisesRegex(ValueError, 'compute capability'):
            launch.idle_devices(['1'], ['7.0'])
        rows.side_effect = [inventory]
        with self.assertRaisesRegex(ValueError, 'twice'):
            launch.idle_devices(['4', 'test-primary'], ['7.0', '7.0'])
        rows.side_effect = [inventory, []]
        self.assertEqual(launch.idle_devices(['4', '1'], ['7.0', '8.6']),
                         ['test-primary', 'test-aux'])

    def test_artifact_integrity(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / 'fixture'
            path.write_bytes(b'original')
            expected = {'model': hashlib.sha256(path.read_bytes()).hexdigest()}
            args = SimpleNamespace(model=path)
            launch.verify_artifacts(args, expected)
            path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                launch.verify_artifacts(args, expected)

    @unittest.skipUnless(os.environ.get('THUNDER_SERVER_HELP_BINARY'), 'optional compiled CLI check')
    def test_every_switch_is_in_compiled_help(self):
        output = subprocess.check_output([os.environ['THUNDER_SERVER_HELP_BINARY'], '--help'], text=True)
        switches = set(re.findall(r'(?<![\w-])--?[A-Za-z][\w-]*(?![\w-])', output))
        for name in launch.PROFILES:
            required = {a for a in launch.load_profile(name)['arguments'] if a.startswith('-')}
            self.assertEqual(required - switches, set(), name)


if __name__ == '__main__':
    unittest.main()
