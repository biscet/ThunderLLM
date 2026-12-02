#!/usr/bin/env python3
"""Print a native ThunderLLM launch plan, or execute it on idle selected GPUs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
PROFILES = ('qwen131k', 'glm98k')


def load_profile(name):
    return json.loads((HERE / (name + '.json')).read_text())


def file_path(value):
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f'File does not exist: {path}')
    return path


def build_plan(args, profile):
    binary = args.server
    if not os.access(binary, os.X_OK):
        raise ValueError(f'The server is not executable: {binary}')
    if args.port is not None and not 1 <= args.port <= 65535:
        raise ValueError('Port must be between 1 and 65535.')
    devices = [d.strip() for d in args.devices.split(',')]
    expected = len(profile['compute_capabilities'])
    if len(devices) != expected or len(set(devices)) != expected or any(not d for d in devices):
        raise ValueError(f'This profile requires {expected} distinct CUDA device selectors.')
    values = {key: str(getattr(args, key)) for key in profile['artifacts']}
    values['port'] = str(args.port if args.port is not None else profile['port'])
    if hasattr(args, 'log'):
        logfile = args.log.expanduser().resolve()
        if not logfile.parent.is_dir():
            raise ValueError('The log directory must exist.')
        if logfile.exists() and not logfile.is_file():
            raise ValueError('The log destination must be a regular file.')
        if logfile in {binary, *(getattr(args, key) for key in profile['artifacts'])}:
            raise ValueError('The log destination overlaps a required input.')
        values['log'] = str(logfile)
    command = [str(binary)] + [item.format_map(values) for item in profile['arguments']]
    overrides = dict(profile['environment'], CUDA_VISIBLE_DEVICES=','.join(devices))
    if args.library_dir:
        dirs = [p.expanduser().resolve() for p in args.library_dir]
        if not all(p.is_dir() for p in dirs):
            raise ValueError('Each library directory must exist.')
        inherited = os.environ.get('LD_LIBRARY_PATH')
        paths = [str(p) for p in dirs] + ([inherited] if inherited else [])
        overrides['LD_LIBRARY_PATH'] = os.pathsep.join(paths)
    return command, overrides


def verify_artifacts(args, expected):
    for key, digest in expected.items():
        hasher = hashlib.sha256()
        with getattr(args, key).open('rb') as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                hasher.update(chunk)
        if hasher.hexdigest() != digest:
            raise ValueError(f'The {key} artifact differs from the profile SHA-256.')


def nvidia_rows(fields, apps=False):
    mode = '--query-compute-apps=' if apps else '--query-gpu='
    cmd = ['nvidia-smi', mode + ','.join(fields), '--format=csv,noheader,nounits']
    output = subprocess.check_output(cmd, text=True)
    return [[field.strip() for field in row] for row in csv.reader(output.splitlines()) if row]


def idle_devices(selectors, capabilities):
    # Resolve index selectors to UUIDs before setting CUDA_VISIBLE_DEVICES.
    inventory = {alias: (uuid, cap) for index, uuid, cap in nvidia_rows(['index', 'uuid', 'compute_cap'])
                 for alias in (index, uuid)}
    chosen = []
    for selector, expected in zip(selectors, capabilities):
        if selector not in inventory:
            raise ValueError('Selected GPU is absent from the NVIDIA inventory.')
        uuid, cap = inventory[selector]
        if cap != expected:
            raise ValueError(f'The selected GPU must have compute capability {expected}.')
        if uuid in chosen:
            raise ValueError('A physical GPU was selected twice.')
        chosen.append(uuid)
    if any(row[0] in chosen for row in nvidia_rows(['gpu_uuid', 'pid'], apps=True)):
        raise ValueError('A selected GPU has a compute client. Launch cancelled.')
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='profile', required=True)
    for name in PROFILES:
        profile = load_profile(name)
        sub = subparsers.add_parser(name)
        sub.add_argument('--server', required=True, type=file_path)
        sub.add_argument('--devices', required=True, help='NVIDIA indices or UUIDs, ordered main then auxiliary')
        for artifact in profile['artifacts']:
            sub.add_argument('--' + artifact, required=True, type=file_path)
        if name == 'qwen131k':
            sub.add_argument('--log', required=True, type=Path)
        sub.add_argument('--library-dir', type=Path, action='append', default=[])
        sub.add_argument('--port', type=int)
        sub.add_argument('--execute', action='store_true', help='require idle selected GPUs, then replace this process')
    args = parser.parse_args()
    profile = load_profile(args.profile)
    try:
        command, env = build_plan(args, profile)
        if not args.execute:
            print(json.dumps({'profile': args.profile, 'command': command, 'environment_overrides': env},
                             indent=2))
            return
        if not shutil.which('nvidia-smi'):
            raise ValueError('NVIDIA inventory is required for execution.')
        verify_artifacts(args, profile['sha256'])
        selected = idle_devices(env['CUDA_VISIBLE_DEVICES'].split(','), profile['compute_capabilities'])
        env['CUDA_VISIBLE_DEVICES'] = ','.join(selected)
        blocked = {'GGML_CUDA_ENABLE_UNIFIED_MEMORY', 'GGML_CUDA_DEVICES', 'GGML_SCHED_DEBUG', 'NVIDIA_VISIBLE_DEVICES'}
        inherited = {key: value for key, value in os.environ.items()
                     if key not in blocked and not key.startswith(('LLAMA_ARG_', 'QWEN38_'))}
        os.execve(command[0], command, {**inherited, **env})
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
