import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import launch


class FastLoraTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        folder = Path(work.name)
        self.lora = folder / 'one adapter.gguf'
        # Header fixture only. The server validates adapter metadata and tensors.
        self.lora.write_bytes(struct.pack('<4sIQQ', b'GGUF', 3, 2, 4) + bytes(256))
        model = folder / 'swift-00001-of-00002.gguf'
        second = folder / 'swift-00002-of-00002.gguf'
        for path in (model, second, folder / 'vision', folder / 'ids', folder / 'template'):
            path.touch()
        self.argv = [str(launch.HERE / 'launch.py'), 'swift-512k', '--server', sys.executable,
                     '--devices', '0,1', '--model', str(model), '--mmproj', str(folder / 'vision'),
                     '--draft-ids', str(folder / 'ids'), '--ru-template', str(folder / 'template')]
        clean = patch.dict(os.environ, {'THUNDER_SWIFT_VOLTA_V2': '1', 'THUNDER_SWIFT_VOLTA_V21': '1',
                                       'THUNDER_SWIFT_VOLTA_V22': '1'})
        clean.start()
        self.addCleanup(clean.stop)

    def test_plan_appends_one_server_option(self):
        def plan(*extra):
            return json.loads(subprocess.check_output([sys.executable, *self.argv, '--fast', *extra], text=True))

        before = plan()
        after = plan('--lora', str(self.lora))
        self.assertEqual(after['command'], before['command'] + ['--lora', str(self.lora.resolve())])
        self.assertEqual(after['environment_overrides'], before['environment_overrides'])
        self.assertEqual(after['environment_overrides']['THUNDER_SWIFT_FAST'], '1')

    def test_invalid_combinations(self):
        opt = ['--lora', str(self.lora)]
        for extra, message in [(opt, 'requires --fast'), (['--fast', *opt, *opt], 'only one'),
                               (['--fast', '--lora', str(self.lora) + '.missing'], 'does not exist')]:
            with self.subTest(extra=extra):
                result = subprocess.run([sys.executable, *self.argv, *extra], text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)

    def test_kernel_overrides(self):
        for key in ('THUNDER_SWIFT_VOLTA_V2', 'THUNDER_SWIFT_VOLTA_V21', 'THUNDER_SWIFT_VOLTA_V22'):
            with self.subTest(key=key), patch.dict(os.environ, {key: '0'}):
                with self.assertRaisesRegex(ValueError, key):
                    launch.fast_lora_path(SimpleNamespace(fast=True, lora=[self.lora]))

    def test_bad_files(self):
        for data, reason in [(b'version https://git-lfs.github.com/spec/v1\n', 'Git LFS'),
                             (b'GGUF', 'Expected a GGUF'),
                             (struct.pack('<4sIQQ', b'GGUF', 3, 260, 12), 'incomplete')]:
            self.lora.write_bytes(data)
            with self.assertRaisesRegex(ValueError, reason):
                launch.fast_lora_path(SimpleNamespace(fast=True, lora=[self.lora]))
        for name in ('a,b', 'a"b', 'a\nb'):
            with self.assertRaisesRegex(ValueError, 'commas'):
                launch.fast_lora_path(SimpleNamespace(fast=True, lora=[Path(name)]))

    def test_execute_preserves_checks_and_adapter(self):
        argv = [*self.argv, '--fast', '--lora', str(self.lora), '--execute']
        with patch.object(sys, 'argv', argv), patch('launch.shutil.which', return_value='nvidia-smi'), \
                patch('launch.check_ple_memory') as memory, patch('launch.check_volta_memory') as volta, \
                patch('launch.idle_devices', return_value=['main', 'aux']) as idle, \
                patch('launch.nvidia_rows', return_value=[['aux', '2000']]), patch('launch.os.execve') as execute:
            launch.main()
            idle.assert_called_once_with(['0', '1'], ['7.0', '8.6'])
            memory.assert_called()
            volta.assert_called_once_with('main')
            execute.assert_called_once()
            _, command, env = execute.call_args.args
            self.assertEqual(command[-2:], ['--lora', str(self.lora.resolve())])
            self.assertEqual(env['THUNDER_SWIFT_FAST'], '1')
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'], 'main,aux')


    def test_external_mtp(self):
        def plan(*extra):
            return json.loads(subprocess.check_output([sys.executable, *self.argv, *extra], text=True))

        draft = self.lora.with_name('draft file.gguf')
        draft.write_bytes(struct.pack('<4sIQQ', b'GGUF', 3, 22, 2) + bytes(1024))
        ids = self.lora.with_name('ids')
        ids.write_bytes(struct.pack('<120864i', *range(120864)))
        stock = plan()
        tuned = plan('--mtp-gguf', str(draft))
        optimized = plan('--mtp-gguf', str(draft), '--optimize-mtp')
        self.assertEqual(tuned['command'], stock['command'])
        self.assertEqual(optimized['command'], stock['command'])
        self.assertEqual(tuned['environment_overrides'],
                         dict(stock['environment_overrides'], THUNDER_SWIFT_MTP_GGUF=str(draft.resolve())))
        with_builtin = plan('--optimize-mtp')['environment_overrides']
        self.assertNotIn('THUNDER_SWIFT_MTP_GGUF', with_builtin)
        for key in launch.SWIFT_OPTIMIZATIONS:
            self.assertEqual(optimized['environment_overrides']['THUNDER_SWIFT_' + key], '1')
            self.assertEqual(with_builtin['THUNDER_SWIFT_' + key], '1')
            self.assertNotIn('THUNDER_SWIFT_' + key, tuned['environment_overrides'])

    def test_mtp_guards(self):
        def reject(message, argv):
            result = subprocess.run([sys.executable, *argv], text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(message, result.stderr)

        args = ['--mtp-gguf', str(self.lora)]
        reject('--draft-ids', [*self.argv[:-4], *args])
        reject('Standard', [*self.argv, *args, '--fast'])
        reject('Standard', [*self.argv, '--fast', '--optimize-mtp'])
        reject('120864', [*self.argv, *args])
        ids = self.lora.with_name('ids')
        ids.write_bytes(bytes(120864 * 4))
        reject('increasing', [*self.argv, *args])
        ids.write_bytes(struct.pack('<120864i', *range(120864)))
        reject('22 dense', [*self.argv, *args])
        reject('only one', [*self.argv, *args, *args])
        self.lora.write_bytes(b'version https://git-lfs.github.com/spec/v1\n')
        reject('Git LFS', [*self.argv, *args])
        with patch.dict(os.environ, {'THUNDER_SWIFT_VOLTA_V22': '0'}):
            reject('THUNDER_SWIFT_VOLTA_V22', [*self.argv, '--optimize-mtp'])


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
                        '--server', str(server), '--devices', '7,3' if len(spec['compute_capabilities']) == 2 else '7',
                        '--port', '23456', '--library-dir', str(folder)]
                for key in spec['artifacts']:
                    artifact = folder / ('sample ' + key)
                    if (name.startswith('qwen4-') or name == 'swift-512k') and key == 'model':
                        artifact = folder / 'sample model-00001-of-00002.gguf'
                        (folder / 'sample model-00002-of-00002.gguf').write_bytes(b'ple')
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
                if not name.startswith('qwen4-') and name != 'swift-512k':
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
                elif name == 'qwen4-256k-dflash2':
                    for key, expected in {
                        '--device': 'CUDA0', '--fit': 'off', '--gpu-layers': 'all', '--lazy-mode': 'off',
                        '--override-tensor': '^per_layer_token_embd[.]weight$=CUDA1,^token_embd[.]weight$=CUDA0',
                        '--ctx-size': '262656', '--cache-type-k': 'q8_0', '--cache-type-v': 'q8_0',
                        '--spec-type': 'draft-dflash', '--spec-draft-n-max': '3', '--spec-draft-device': 'CUDA0',
                        '--spec-draft-model': str((folder / 'sample draft').resolve()),
                        '--spec-draft-ngl': 'all', '--spec-draft-override-tensor': '.*=CUDA0',
                        '--spec-draft-type-k': 'q8_0', '--spec-draft-type-v': 'q8_0', '--spec-draft-sampling': 'greedy',
                    }.items():
                        self.assertEqual(cmd[cmd.index(key) + 1], expected)
                    fast = json.loads(subprocess.check_output([*argv, '--draft-length', '2'], text=True))
                    expected_cmd = list(cmd)
                    expected_cmd[cmd.index('--spec-draft-n-max') + 1] = '2'
                    self.assertEqual(fast['command'], expected_cmd)
                    self.assertEqual(fast['environment_overrides'], env)
                    self.assertNotIn('THUNDER_QWEN4_RESIDENT', env)
                    self.assertEqual(env['GGML_CUDA_SM70_MOE_DOWN'], '1')
                    self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '7,3')
                    self.assertEqual(spec['compute_capabilities'], ['7.0', '8.6'])
                    self.assertEqual(set(spec['sha256']), {'model','model_part2','draft'})
                elif name == 'swift-512k':
                    self.assertEqual(env['THUNDER_SWIFT_VOLTA'], '1')
                    self.assertEqual(env['THUNDER_QWEN4_RESIDENT'], '1')
                    self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '7,3')
                    self.assertEqual(env['THUNDER_SWIFT_FAST'], '0')
                    fast = json.loads(subprocess.check_output([*argv, '--fast'], text=True))
                    self.assertEqual(fast['command'], cmd)
                    self.assertEqual(fast['environment_overrides'], dict(env, THUNDER_SWIFT_FAST='1'))
                    self.assertNotIn('THUNDER_SWIFT_DRAFT_IDS', env)
                    self.assertNotIn('--chat-template-file', cmd)
                    self.assertEqual(spec['max_swap_bytes'], 0)
                    for key, expected in {
                        '--device': 'CUDA0', '--mmproj-device': 'CUDA1', '--ctx-size': '524800',
                        '--parallel': '1', '--ctx-checkpoints': '2', '--cache-ram': '0',
                        '--n-predict': '-1', '--reasoning-budget': '-1', '--temp': '1.0',
                        '--spec-type': 'draft-mtp', '--spec-draft-n-max': '3',
                    }.items():
                        self.assertEqual(cmd[cmd.index(key) + 1], expected)
                    ids, template = folder / 'draft.bin', folder / 'ru.jinja'
                    ids.touch()
                    template.touch()
                    ru = json.loads(subprocess.check_output(
                        [*argv, '--draft-ids', str(ids), '--ru-template', str(template)], text=True))
                    for command in (cmd, ru['command']):
                        self.assertEqual(command.count('--cache-prompt'), 1)
                        self.assertNotIn('--no-cache-prompt', command)
                    self.assertEqual(ru['environment_overrides']['THUNDER_SWIFT_DRAFT_IDS'], str(ids.resolve()))
                    self.assertEqual(ru['command'][-2:], ['--chat-template-file', str(template.resolve())])
                    self.assertEqual(ru['command'][cmd.index('--temp') + 1], '0.5')
                elif name.startswith('qwen4-'):
                    vision = name == 'qwen4-512k-vision'
                    if vision:
                        self.assertIn('--metrics', cmd)
                        self.assertEqual(cmd[cmd.index('--mmproj-device') + 1], 'CUDA1')
                        self.assertEqual(cmd[cmd.index('--mmproj') + 1], str((folder / 'sample mmproj').resolve()))
                    for key, expected in {
                        '--parallel': '1', '--device': 'CUDA0', '--gpu-layers': 'all', '--fit': 'off',
                        '--override-tensor': '^token_embd[.]weight$=CUDA0',
                        '--ctx-size': '524800' if vision else '262656', '--ubatch-size': '2048', '--batch-size': '2048',
                        '--cache-type-k': 'q8_0', '--cache-type-v': 'q8_0', '--cache-ram': '0',
                        '--spec-type': 'draft-mtp', '--spec-draft-n-max': '3', '--spec-draft-window': '0',
                        '--spec-draft-type-k': 'q8_0', '--spec-draft-type-v': 'q8_0',
                        '--load-mode': 'dio', '--lazy-mode': 'on',
                    }.items():
                        self.assertEqual(cmd[cmd.index(key) + 1], expected)
                    self.assertNotIn('--no-host', cmd)
                    self.assertEqual(env['THUNDER_QWEN4_RESIDENT'], '1')
                    self.assertEqual(env['GGML_CUDA_ROUTER_GRID'], '1')
                    self.assertNotIn('--spec-draft-model', cmd)
                    self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '7,3' if vision else '7')
                    self.assertEqual(set(spec['sha256']), {'model','model_part2','mmproj'} if vision else {'model','model_part2'})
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

    def test_split_model_integrity(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            blob = folder / 'blob'
            blob.write_bytes(b'weights')
            first = folder / 'model-00001-of-00002.gguf'
            first.symlink_to(blob)
            args = SimpleNamespace(model=launch.split_model_path(first))
            with self.assertRaisesRegex(ValueError, 'Missing PLE'):
                launch.model_part2(args.model)
            other = folder / 'model-00002-of-00002.gguf'
            other.write_bytes(b'table')
            with self.assertRaisesRegex(ValueError, 'first GGUF'):
                launch.model_part2(other)
            expected = {'model': hashlib.sha256(b'weights').hexdigest(),
                        'model_part2': hashlib.sha256(b'table').hexdigest()}
            launch.verify_artifacts(args, expected)
            other.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'model_part2'):
                launch.verify_artifacts(args, expected)

    @patch('launch.nvidia_rows')
    def test_volta_memory(self, rows):
        rows.return_value = [['primary', '32700'], ['small', '16200']]
        launch.check_volta_memory('primary')
        with self.assertRaisesRegex(ValueError, '31 GiB free'):
            launch.check_volta_memory('small')

    @patch('launch.nvidia_rows')
    def test_auxiliary_ple_memory(self, rows):
        rows.return_value = [['aux', '12000'], ['small', '11000']]
        launch.check_gpu_ple_memory('aux')
        for device in ('small', 'missing'):
            with self.assertRaisesRegex(ValueError, '11500 MiB'):
                launch.check_gpu_ple_memory(device)

    def test_host_memory_and_swap(self):
        with tempfile.TemporaryDirectory() as work:
            proc = Path(work) / 'proc'
            root = Path(work) / 'cgroup'
            group = root / 'slice' / 'job'
            (proc / 'self').mkdir(parents=True)
            group.mkdir(parents=True)
            (proc / 'self/cgroup').write_text('0::/slice/job')
            (proc / 'meminfo').write_text('MemAvailable: 13000000 kB')
            (group / 'memory.max').write_text('max')
            (group.parent / 'memory.max').write_text('max')
            (group / 'memory.swap.current').write_text('0')
            for setting in (None, 'max', '4096'):
                if setting:
                    (group / 'memory.swap.max').write_text(setting)
                with self.assertRaisesRegex(ValueError, 'MemorySwapMax=0'):
                    launch.check_ple_memory(proc, root)
            (group / 'memory.swap.max').write_text('0')
            launch.check_ple_memory(proc, root)
            (group / 'memory.swap.current').write_text('4096')
            with self.assertRaisesRegex(ValueError, 'already uses swap'):
                launch.check_ple_memory(proc, root)
            (group / 'memory.swap.current').write_text('0')
            (group.parent / 'memory.max').write_text(str(12 * 1024**3))
            (group.parent / 'memory.current').write_text(str(1024**3))
            (group.parent / 'memory.stat').write_text('inactive_file 0')
            with self.assertRaisesRegex(ValueError, 'available host memory'):
                launch.check_ple_memory(proc, root)
            (group.parent / 'memory.stat').write_text('inactive_file ' + str(1024**3))
            launch.check_ple_memory(proc, root)
            (proc / 'meminfo').write_text('MemAvailable: 11000000 kB')
            with self.assertRaisesRegex(ValueError, 'available host memory'):
                launch.check_ple_memory(proc, root)
            max_swap_bytes = launch.load_profile('qwen4-512k-vision')['max_swap_bytes']
            self.assertEqual(max_swap_bytes, 8 * 1024**3)
            (group / 'memory.swap.max').write_text(str(max_swap_bytes))
            with self.assertRaisesRegex(ValueError, 'available host memory'):
                launch.check_ple_memory(proc, root, max_swap_bytes=max_swap_bytes)
            (proc / 'meminfo').write_text('MemAvailable: 13000000 kB')
            launch.check_ple_memory(proc, root, max_swap_bytes=max_swap_bytes)
            for setting in ('max', str(max_swap_bytes + 4096)):
                (group / 'memory.swap.max').write_text(setting)
                with self.assertRaisesRegex(ValueError, 'MemorySwapMax=8589934592'):
                    launch.check_ple_memory(proc, root, max_swap_bytes=max_swap_bytes)

    @unittest.skipUnless(os.environ.get('THUNDER_SERVER_HELP_BINARY'), 'optional compiled CLI check')
    def test_every_switch_is_in_compiled_help(self):
        output = subprocess.check_output([os.environ['THUNDER_SERVER_HELP_BINARY'], '--help'], text=True)
        switches = set(re.findall(r'(?<![\w-])--?[A-Za-z][\w-]*(?![\w-])', output))
        self.assertIn('--lora', switches)
        for name in launch.PROFILES:
            required = {a for a in launch.load_profile(name)['arguments'] if re.match(r'^--?[a-zA-Z]', a)}
            self.assertEqual(required - switches, set(), name)


if __name__ == '__main__':
    unittest.main()
