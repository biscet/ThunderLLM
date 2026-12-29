#!/usr/bin/env python3
"""Print a native ThunderLLM launch plan, or execute it on idle selected GPUs."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess

HERE = Path(__file__).resolve().parent
QWEN4_PROFILES = ('qwen4-256k', 'qwen4-512k-vision', 'qwen4-256k-dflash2', 'swift-512k')
NANO_PROFILES = ('mistral-nano-256k-q3', 'mistral-nano-256k-q4')
PROFILES = ('qwen131k', 'glm98k', *QWEN4_PROFILES, *NANO_PROFILES)
ABLITERATED_LORA = {
    **dict.fromkeys(QWEN4_PROFILES, 'Qwen4-35B-A3B-abliterated-LoRA.gguf'),
    **dict.fromkeys(NANO_PROFILES, 'Mistral-5-Nano-95B-A7B-abliterated-LoRA.gguf'),
}


def load_profile(name):
    return json.loads((HERE / (name + '.json')).read_text())


def file_path(value):
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f'File does not exist: {path}')
    return path


def split_model_path(value):
    # Keep the GGUF filename when a Hub snapshot points to a content-addressed blob.
    path = Path(value).expanduser().absolute()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f'File does not exist: {path}')
    return path


def model_part2(model, label='PLE'):
    first = '-00001-of-00002.gguf'
    if not model.name.endswith(first) or len(model.name) <= len(first):
        raise ValueError('Supply the first GGUF file ending in -00001-of-00002.gguf.')
    sibling = model.with_name(model.name[:-len(first)] + '-00002-of-00002.gguf')
    if not sibling.is_file():
        raise ValueError(f'Missing {label} shard: {sibling}')
    return sibling


# Only these target blocks have routed up/down matrices in the pinned Nano GGUFs.
NANO_MOE = {3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20,
            22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37}


def nano_cpu_experts(value):
    if value == 'none':
        return []
    parts = value.split(',')
    if not all(p.isascii() and p.isdecimal() for p in parts):
        raise argparse.ArgumentTypeError('Expected comma-separated Nano MoE block numbers, or none.')
    blocks = list(map(int, parts))
    if len(set(blocks)) != len(blocks) or not set(blocks) <= NANO_MOE:
        raise argparse.ArgumentTypeError('Expected distinct Nano MoE block numbers, or none.')
    return blocks


def nano_split(value):
    parts = value.split(',')
    if len(parts) != 2 or not all(p.isascii() and p.replace('.', '', 1).isdecimal()
                                  and 0 < float(p) < math.inf for p in parts):
        raise argparse.ArgumentTypeError('Expected two positive split weights, e.g. 13,28.')
    return value


def nano_arguments(args, profile):
    extra = []
    if args.cpu_experts:
        blocks = '|'.join(map(str, args.cpu_experts))
        extra.extend(['--override-tensor', f'^blk[.]({blocks})[.]ffn_(up|down)_exps[.]weight$=CPU', '--no-op-offload'])
    if args.draft:
        depth = profile['draft_length'] if args.draft_length is None else args.draft_length
        arguments = profile['arguments']
        ubatch = int(arguments[arguments.index('--ubatch-size') + 1])
        if not 0 < depth < ubatch:
            raise ValueError('MTP depth must be positive and leave room for verification in one microbatch.')
        extra.extend(['--spec-type', 'draft-mtp', '--spec-draft-model', str(args.draft),
                      '--spec-draft-device', 'CUDA1', '--spec-draft-ngl', 'all',
                      '--spec-draft-n-max', str(depth), '--spec-draft-window', '0',
                      '--spec-draft-type-k', 'q8_0', '--spec-draft-type-v', 'q8_0'])
        if profile.get('draft_ubatch'):
            extra.extend(['--spec-draft-n-ubatch', str(profile['draft_ubatch'])])
    elif args.draft_length is not None:
        raise ValueError('Pass --draft-model to set the MTP draft length.')
    return extra


def fast_lora_path(args):
    if not args.fast:
        raise ValueError('The Swift profile requires --fast when using --lora.')
    if len(args.lora) != 1:
        raise ValueError('Select only one Fast LoRA.')
    for key in ('THUNDER_SWIFT_VOLTA_V2', 'THUNDER_SWIFT_VOLTA_V21', 'THUNDER_SWIFT_VOLTA_V22'):
        if os.environ.get(key) == '0' or (key.endswith('V22') and os.environ.get(key, '1') != '1'):
            raise ValueError(f'{key} disables Fast. Unset it before loading a Fast LoRA.')

    path = args.lora[0]
    # llama-server parses --lora as a CSV list, even for one path.
    if any(c in str(path) for c in ',"\r\n'):
        raise ValueError('Use a LoRA path without commas, quotes or line breaks.')
    return checked_lora_path(path)


def checked_lora_path(path):
    if not path.is_file():
        raise ValueError(f'LoRA file does not exist: {path}')
    with path.open('rb') as stream:
        header = stream.read(48)
    if header.startswith(b'version https://git-lfs.github.com/spec/'):
        raise ValueError('The LoRA is a Git LFS pointer. Fetch the actual GGUF file.')
    if len(header) < 24 or header[:4] != b'GGUF':
        raise ValueError('Expected a GGUF LoRA file.')
    version, tensors, fields = struct.unpack_from('<IQQ', header, 4)
    if version not in (2, 3) or tensors < 2 or not fields or path.stat().st_size < 24 + 24 * tensors + 12 * fields:
        raise ValueError('Invalid or incomplete GGUF LoRA header.')
    return str(path)


SWIFT_OPTIMIZATIONS = ('LOOKUP15', 'COMPACT16', 'BANS17', 'BUDGET17', 'PEN17', 'SOFT18')


def swift_mtp_options(args, overrides):
    if not (args.mtp_gguf or args.optimize_mtp):
        return
    if args.fast:
        raise ValueError('External and optimized MTP require Standard. Remove --fast.')
    for key in ('THUNDER_SWIFT_VOLTA_V2', 'THUNDER_SWIFT_VOLTA_V21', 'THUNDER_SWIFT_VOLTA_V22'):
        if os.environ.get(key) == '0' or (key.endswith('V22') and os.environ.get(key, '1') != '1'):
            raise ValueError(f'{key} disables the required Swift kernels.')
    if not args.draft_ids:
        raise ValueError('Pass the matching compact vocabulary with --draft-ids.')
    if args.draft_ids.stat().st_size != 120864 * 4:
        raise ValueError('Expected 120864 int32 entries in --draft-ids.')
    ids = struct.unpack('<120864i', args.draft_ids.read_bytes())
    if ids[0] != 0 or ids[-1] >= 248320 or any(x >= y for x, y in zip(ids, ids[1:])):
        raise ValueError('Invalid draft token IDs. Expected increasing IDs from zero within the target vocabulary.')
    if args.mtp_gguf:
        if len(args.mtp_gguf) != 1:
            raise ValueError('Select only one MTP GGUF.')
        path = args.mtp_gguf[0]
        with path.open('rb') as stream:
            header = stream.read(48)
        if header.startswith(b'version https://git-lfs.github.com/spec/'):
            raise ValueError('Fetch the actual MTP GGUF instead of a Git LFS pointer.')
        if len(header) < 24 or header[:4] != b'GGUF':
            raise ValueError('Expected an MTP GGUF.')
        version, tensors, fields = struct.unpack_from('<IQQ', header, 4)
        if version != 3 or tensors != 22 or not fields or path.stat().st_size < 24 + 24 * tensors + 12 * fields:
            raise ValueError('Expected a complete GGUF v3 with 22 dense Swift MTP tensors.')
        overrides['THUNDER_SWIFT_MTP_GGUF'] = str(path)
    if args.optimize_mtp:
        overrides.update({'THUNDER_SWIFT_' + key: '1' for key in SWIFT_OPTIMIZATIONS})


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
    if (profile.get('split_model') or 'model_part2' in profile['sha256']):
        model_part2(args.model, 'GGUF' if args.profile in NANO_PROFILES else 'PLE')
    if args.profile in NANO_PROFILES:
        values['tensor_split'] = args.tensor_split
    if hasattr(args, 'draft_length'):
        values['draft_length'] = str(args.draft_length)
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
    if args.profile in NANO_PROFILES:
        command.extend(nano_arguments(args, profile))
    if args.profile == 'swift-512k':
        overrides['THUNDER_SWIFT_FAST'] = '1' if args.fast else '0'
        swift_mtp_options(args, overrides)
        if args.draft_ids:
            overrides['THUNDER_SWIFT_DRAFT_IDS'] = str(args.draft_ids)
        if args.ru_template:
            command[command.index('--temp') + 1] = '0.5'
            command.extend(['--jinja', '--chat-template-file', str(args.ru_template)])
        if args.lora:
            command.extend(['--lora', fast_lora_path(args)])
    if getattr(args, 'abliterated_lora', None):
        if len(args.abliterated_lora) != 1:
            raise ValueError('Select only one abliterated LoRA.')
        path = args.abliterated_lora[0] or args.model.with_name(ABLITERATED_LORA[args.profile]).resolve()
        if getattr(args, 'lora', None) and path.samefile(args.lora[0]):
            raise ValueError('The abliterated LoRA is already selected with --lora.')
        command.extend(['--abliterated-lora', checked_lora_path(path)])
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
        path = model_part2(args.model) if key == 'model_part2' else getattr(args, key)
        with path.open('rb') as stream:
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


def check_ple_memory(proc=Path('/proc'), root=Path('/sys/fs/cgroup'), *, max_swap_bytes=0):
    # Check the kernel setting in the launching process's own cgroup.
    # The server inherits the same limit across execve.
    help_text = f'Use systemd-run --user --scope -p MemorySwapMax={max_swap_bytes} with cgroup v2.'
    lines = (proc / 'self/cgroup').read_text().splitlines()
    path = next((line[3:] for line in lines if line.startswith('0::/')), None)
    if not path or '..' in Path(path).parts:
        raise ValueError(help_text)
    group = root / path.lstrip('/')
    swap = group / 'memory.swap.max'
    swap_limit = swap.read_text().strip() if swap.is_file() else ''
    if not swap_limit.isdecimal() or int(swap_limit) > max_swap_bytes:
        raise ValueError(help_text)
    if int((group / 'memory.swap.current').read_text()) != 0:
        raise ValueError('The launch cgroup already uses swap. ' + help_text)

    meminfo = (proc / 'meminfo').read_text().splitlines()
    available = next((int(line.split()[1]) * 1024 for line in meminfo if line.startswith('MemAvailable:')), 0)
    # MemAvailable is system-wide. Also consider tighter limits inherited
    # from the unit or a parent slice, allowing inactive file cache reclamation.
    while group != root:
        limit = (group / 'memory.max').read_text().strip()
        if limit != 'max':
            used = int((group / 'memory.current').read_text())
            stats = dict(line.split() for line in (group / 'memory.stat').read_text().splitlines())
            reclaim = int(stats.get('inactive_file', '0'))
            available = min(available, int(limit) - max(0, used - reclaim))
        group = group.parent
    if available < 11900 * 1024 * 1024:
        raise ValueError('Qwen4 PLE requires at least 11900 MiB of available host memory.')


def check_volta_memory(uuid):
    free = dict(nvidia_rows(['uuid', 'memory.free']))
    if int(free.get(uuid, '0')) < 31 * 1024:
        raise ValueError('Qwen4 requires an idle 32 GiB Volta GPU with at least 31 GiB free.')


def check_gpu_ple_memory(uuid):
    free = dict(nvidia_rows(['uuid', 'memory.free']))
    # 10,986.57 MiB for PLE, plus the CUDA context and a margin for work buffers.
    if int(free.get(uuid, '0')) < 11500:
        raise ValueError('The auxiliary GPU needs at least 11500 MiB free for Qwen4 PLE.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='profile', required=True)
    for name in PROFILES:
        profile = load_profile(name)
        sub = subparsers.add_parser(name)
        sub.add_argument('--server', required=True, type=file_path)
        sub.add_argument('--devices', required=True, help='NVIDIA indices or UUIDs, ordered main then auxiliary')
        for artifact in profile['artifacts']:
            split = artifact == 'model' and (profile.get('split_model') or 'model_part2' in profile['sha256'])
            sub.add_argument('--' + artifact, required=True, type=split_model_path if split else file_path)
        if name in ABLITERATED_LORA:
            adapter = sub.add_mutually_exclusive_group()
            adapter.add_argument('--abliterated', dest='abliterated_lora', action='append_const', const=None,
                                 help=f'load {ABLITERATED_LORA[name]} beside the model')
            adapter.add_argument('--abliterated-lora', type=file_path, action='append', metavar='GGUF',
                                 help='load an abliterated LoRA from a local GGUF file')
        if name in NANO_PROFILES:
            sub.add_argument('--draft-model', '--draft', dest='draft', type=file_path, metavar='GGUF',
                             help='enable MTP with a separate Nano draft on CUDA1 (V100)')
            sub.add_argument('--draft-length', '--spec-draft-n-max', type=int,
                             help=f"maximum MTP proposals per step (default {profile['draft_length']})")
            sub.add_argument('--tensor-split', type=nano_split, default=profile['tensor_split'],
                             help='relative layer weights for RTX 3060,V100')
            sub.add_argument('--cpu-experts', type=nano_cpu_experts, default=profile['cpu_experts'],
                             help='replace the CPU placement with comma-separated MoE block numbers or none')
        if name == 'qwen4-256k-dflash2':
            sub.add_argument('--draft-length', type=int, choices=(2, 3), default=3,
                             help='maximum DFlash2 proposals per step (default 3)')
        if name == 'swift-512k':
            sub.add_argument('--fast', action='store_true', help='use v14 Fast Q8_0 projections and CUDA fusions')
            sub.add_argument('--lora', type=file_path, action='append', metavar='GGUF',
                             help='load one local Fast correction adapter at scale 1.0 (requires --fast)')
            sub.add_argument('--draft-ids', type=file_path, help='compact MTP vocabulary for the selected draft')
            sub.add_argument('--mtp-gguf', type=file_path, action='append', metavar='GGUF',
                             help='load a separate Standard MTP block with matching --draft-ids')
            sub.add_argument('--optimize-mtp', action='store_true',
                             help='enable prefix lookup, compact top-1 and checked sampling for Standard with --draft-ids')
            sub.add_argument('--ru-template', type=file_path, help='optional Russian guidance template')
        if name == 'qwen131k':
            sub.add_argument('--log', required=True, type=Path)
        sub.add_argument('--library-dir', type=Path, action='append', default=[])
        sub.add_argument('--port', type=int)
        sub.add_argument('--execute', action='store_true', help='require idle selected GPUs, then replace this process')
    args = parser.parse_args()
    profile = load_profile(args.profile)
    max_swap_bytes = profile.get('max_swap_bytes', 0)
    try:
        command, env = build_plan(args, profile)
        if not args.execute:
            print(json.dumps({'profile': args.profile, 'command': command, 'environment_overrides': env},
                             indent=2))
            return
        if not shutil.which('nvidia-smi'):
            raise ValueError('NVIDIA inventory is required for execution.')
        if args.profile in ('qwen4-256k', 'qwen4-512k-vision', 'swift-512k'):
            check_ple_memory(max_swap_bytes=max_swap_bytes)
        expected = dict(profile['sha256'])
        if args.profile in NANO_PROFILES and args.draft:
            expected['draft'] = profile['draft_sha256']
        verify_artifacts(args, expected)
        selected = idle_devices(env['CUDA_VISIBLE_DEVICES'].split(','), profile['compute_capabilities'])
        if args.profile in ('qwen4-256k', 'qwen4-512k-vision', 'swift-512k'):
            check_volta_memory(selected[0])
            check_ple_memory(max_swap_bytes=max_swap_bytes)
        env['CUDA_VISIBLE_DEVICES'] = ','.join(selected)
        blocked = {'GGML_CUDA_ENABLE_UNIFIED_MEMORY', 'GGML_CUDA_DEVICES', 'GGML_SCHED_DEBUG', 'NVIDIA_VISIBLE_DEVICES'}
        blocked.add('THUNDER_SWIFT_MTP_GGUF')
        blocked.update('THUNDER_SWIFT_' + key for key in SWIFT_OPTIMIZATIONS)
        if args.profile in NANO_PROFILES:
            blocked.update({'GGML_CUDA_DISABLE_GRAPHS', 'GGML_CUDA_DISABLE_Q8_SKINNY', 'LLAMA_GRAPH_REUSE_DISABLE',
                            'GGML_CUDA_VOLTA_GRAPH_REPLAY', 'THUNDER_MTP_REUSE_ACCEPTED', 'THUNDER_DISABLE_MIX3',
                            'THUNDER_DISABLE_NEMO_TILES', 'GGML_CUDA_NANO_IQ3'})
            blocked.update(key for key in os.environ if key.startswith('THUNDER_NEMO_'))
        if args.profile == 'swift-512k':
            free = dict(nvidia_rows(['uuid', 'memory.free']))
            if int(free.get(selected[1], '0')) < 1800:
                raise ValueError('Swift requires at least 1800 MiB free on the auxiliary GPU.')
            blocked.update({'GGML_CUDA_DISABLE_GRAPHS', 'LLAMA_GRAPH_REUSE_DISABLE', 'THUNDER_SWIFT_DRAFT_IDS'})
        if args.profile == 'qwen4-256k-dflash2':
            check_volta_memory(selected[0])
            check_gpu_ple_memory(selected[1])
            # This profile puts the embedding table on CUDA1. The native profiles pin it on the host.
            blocked.update({'THUNDER_QWEN4_RESIDENT', 'GGML_CUDA_DISABLE_GRAPHS', 'LLAMA_GRAPH_REUSE_DISABLE',
                            'GGML_CUDA_VOLTA_GRAPH_REPLAY', 'GGML_CUDA_SM70_QSA_VMAX', 'THUNDER_MTP_REUSE_ACCEPTED'})
        inherited = {key: value for key, value in os.environ.items()
                     if key not in blocked and not key.startswith(('LLAMA_ARG_', 'QWEN38_'))}
        os.execve(command[0], command, {**inherited, **env})
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
