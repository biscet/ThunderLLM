#!/usr/bin/env python3
"""Convert a pinned Qwen4 or Nano LoRA to a standalone FP16 GGUF without the base weights."""

import argparse
import hashlib
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'gguf-py'))
import gguf  # noqa: E402


def checked_file(folder, name, digest):
    path = folder / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'SHA-256 mismatch for {path}. Check the revision and fetch the actual LFS file.')
    return path


def qwen4(folder):
    source = checked_file(folder, 'abliteration-lora.gguf',
                          '7d557cf41526074ce8db31f83d59b49acc03d770ae80b71bcdb21588d8b7e126')
    reader = gguf.GGUFReader(source)
    # The source uses alpha=0 (direct scaling). Rank=alpha=1 gives the same multiplier.
    return {t.name: t.data for t in reader.tensors}


def nano(folder):
    from safetensors.numpy import load_file

    source = checked_file(folder, 'adapter_model.safetensors',
                          '5ed08bc1eab63beca5d0d9305f54a33c9da140be599a4ba24d8cf864a7ab1bc1')
    # PEFT already uses the GGUF block indices, unlike the original Mistral checkpoint.
    modules = {
        'self_attn.o_proj': 'attn_output',
        'mlp.routed_expert_up_proj': 'ffn_latent_up',
        'mlp.shared_experts.w2': 'ffn_down_shexp',
    }
    out = {}
    for key, tensor in load_file(source).items():
        m = re.fullmatch(r'base_model\.model\.language_model\.model\.layers\.(\d+)\.(.+)\.lora_([AB])\.weight', key)
        if not m or m[2] not in modules:
            raise ValueError(f'Unexpected PEFT tensor {key}')
        out[f'blk.{m[1]}.{modules[m[2]]}.weight.lora_{m[3].lower()}'] = tensor
    return out


def convert(family, folder, dest):
    if family == 'qwen4':
        tensors = qwen4(folder)
        name, arch, rank, count = 'Qwen4-35B-A3B', 'qwen4exp', 1, 78
        source = 'mrfakename/Qwen4-35B-A3B-abliterated-GGUF'
        revision = '7a50b8a1760eae9aa93269d309c1f199e142656a'
        base = 'Qwen/Qwen4-35B-A3B'
        license_id = 'apache-2.0'
    else:
        tensors = nano(folder)
        name, arch, rank, count = 'Mistral-5-Nano-95B-A7B', 'nemochonk', 3, 72
        source = 'OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored-LoRA'
        revision = '285521667b3f7a061e42ae0564ebd96aabf29896'
        base = 'mistralai/NemoChonk-Nano-95B-A7B-Preview'
        license_id = 'mistral-5-ecosystem-open-weight-license'

    if len(tensors) != 2 * count:
        raise ValueError(f'Expected {count} LoRA pairs')
    for key in tensors:
        prefix = key.rsplit('.', 1)[0]
        a, b = tensors[prefix + '.lora_a'], tensors[prefix + '.lora_b']
        if a.shape[:-2] != b.shape[:-2] or a.shape[-2] != rank or b.shape[-1] != rank:
            raise ValueError(f'Invalid LoRA pair {prefix}')

    dest.mkdir(parents=True, exist_ok=True)
    target = dest / f'{name}-abliterated-LoRA.gguf'
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        path = Path(tmp) / target.name
        w = gguf.GGUFWriter(path, arch)
        w.add_type(gguf.GGUFType.ADAPTER)
        w.add_name(f'{name} abliterated LoRA FP16')
        w.add_author(source.split('/')[0])
        w.add_quantized_by('Egor Prokhorov (biscet)')
        w.add_source_url(f'https://huggingface.co/{source}/tree/{revision}')
        w.add_base_model_count(1)
        w.add_base_model_name(0, base.split('/')[1])
        w.add_base_model_repo_url(0, 'https://huggingface.co/' + base)
        w.add_license(license_id)
        w.add_string(gguf.Keys.Adapter.TYPE, 'lora')
        w.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(rank))
        w.add_string('adapter.lora.task_name', 'abliterated')
        for key in sorted(tensors):
            value = tensors[key].astype(np.float16)
            if not np.isfinite(value).all() or not value.any():
                raise ValueError(f'Invalid F16 values for {key}')
            w.add_tensor(key, value)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

        reader = gguf.GGUFReader(path)
        if {t.name for t in reader.tensors} != tensors.keys():
            raise ValueError('Tensor set changed during conversion')
        for t in reader.tensors:
            if t.data.dtype != np.float16 or not np.array_equal(t.data, tensors[t.name].astype(np.float16)):
                raise ValueError(f'Failed to round-trip {t.name}')
        del t, reader
        path.replace(target)
    print(f'{hashlib.sha256(target.read_bytes()).hexdigest()}  {target}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=('qwen4', 'nano'))
    parser.add_argument('source', type=Path, help='local directory with the original adapter')
    parser.add_argument('output', type=Path, help='destination directory')
    args = parser.parse_args()
    convert(args.family, args.source, args.output)
