#!/usr/bin/env python3
"""Exercise the LibreChat hook and bridge against a temporary native CPU server."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = Path(__file__).resolve().parent
INTEGRATION = HERE.parent
HOST = '127.0.0.1'
ALIAS = 'qwen3.8-27b-q6k'


@contextlib.contextmanager
def child(command, *, log, env):
    process = subprocess.Popen(command, stdout=log, stderr=log, env=env)
    try:
        yield process
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def ready(process, port):
    deadline = time.monotonic() + 15
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'Fixture process exited during startup ({process.returncode})')
        try:
            with opener.open(f'http://{HOST}:{port}/v1/models', timeout=.5) as reply:
                if any(m.get('id') == ALIAS for m in json.load(reply)['data']):
                    return
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(.1)
    raise RuntimeError('Fixture startup timed out')


def verify(args, work):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('LLAMA_ARG_', 'QWEN38_', 'THUNDER_', 'OPENAI_'))}
    env.update(PYTHONDONTWRITEBYTECODE='1', NO_PROXY=HOST, no_proxy=HOST)
    # Reserve both ports at once, releasing each immediately before its own bind.
    with contextlib.ExitStack() as stack:
        reservations = [stack.enter_context(socket.socket()) for _ in range(2)]
        for sock in reservations:
            sock.bind((HOST, 0))
        server_port, bridge_port = [sock.getsockname()[1] for sock in reservations]
        command = [
            str(args.server), '-m', str(args.model), '--host', HOST, '--port', str(server_port),
            '--alias', ALIAS, '--ctx-size', '1024', '--parallel', '2', '--kv-unified',
            '--kv-unified-per-slot', '512', '--device', 'none', '--gpu-layers', '0',
            '--no-op-offload', '--no-kv-offload', '--threads', '2', '--no-warmup',
            '--cache-ram', '0', '--slots', '--jinja', '--chat-template', 'chatml',
            '--log-colors', 'off', '--verbosity', '3',
        ]
        server_log = work / 'native.log'
        log = stack.enter_context(server_log.open('w'))
        reservations[0].close()
        server = stack.enter_context(child(command, log=log, env=env))
        ready(server, server_port)
        env.update(THUNDER_SERVER_HOST=HOST, THUNDER_SERVER_PORT=str(server_port),
                   THUNDER_BRIDGE_PORT=str(bridge_port))
        reservations[1].close()
        bridge = stack.enter_context(child([sys.executable, str(INTEGRATION / 'bridge/bridge.py')],
                                          log=subprocess.DEVNULL, env=env))
        ready(bridge, bridge_port)
        env['THUNDER_CHAT_COMPLETIONS_URL'] = f'http://{HOST}:{bridge_port}/v1/chat/completions'
        if args.openai_sdk:
            env['THUNDER_TEST_OPENAI_SDK'] = str(args.openai_sdk)
        client = subprocess.run(['node', str(HERE / 'reuse-client.cjs')], env=env,
                                text=True, capture_output=True, timeout=30)
        if client.returncode:
            raise RuntimeError('LibreChat hook or bridge check failed: ' + client.stderr.strip())
        result = json.loads(client.stdout)
    slots = [int(i) for i in re.findall(r'launch_slot_:\s+id\s+(\d+)\s+\|.*processing task',
                                        server_log.read_text())]
    if slots != [0, 1, 0]:
        raise RuntimeError(f'Unexpected native slot order: {slots}')
    return dict(result, native_slots=slots, backend='CPU', transport='stream' if args.openai_sdk else 'json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', required=True, type=Path, help='ThunderLLM llama-server executable')
    parser.add_argument('--model', required=True, type=Path, help='public stories260K.gguf fixture')
    parser.add_argument('--openai-sdk', type=Path, help='installed Node openai package for the optional SSE run')
    args = parser.parse_args()
    args.server = args.server.expanduser().resolve()
    args.model = args.model.expanduser().resolve()
    if args.openai_sdk:
        args.openai_sdk = args.openai_sdk.expanduser().resolve()
    if not os.access(args.server, os.X_OK) or not args.server.is_file() or not args.model.is_file():
        parser.error('Supply an executable server and a readable stories260K GGUF')
    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    with tempfile.TemporaryDirectory(prefix='thunder-prefix-test-') as name:
        print(json.dumps(verify(args, Path(name)), indent=2))


if __name__ == '__main__':
    main()
