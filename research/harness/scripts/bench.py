#!/usr/bin/env python3
"""GPU-only, isolated llama-server benchmark. Defaults to a plan, never a load."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

from gguf_info import inspect

CASES = ['single-v100', 'single-rtx', 'control-v100', 'layer', 'row', 'tensor',
         'draft', 'mtp', 'ngram', 'aux-isolated', 'aux-colocated']
TARGET_SHA256 = '6cac55f876015d6d4b94b1656d23f79f424ac9b583652aedf0633dba116576a8'
TARGET_NAME = 'Qwen3.8-27B-UD-Q6_K.gguf'
TARGET_BYTES = 21980441504


class Refused(RuntimeError):
    pass


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def environment(config):
    env = {k:v for k,v in os.environ.items() if not k.startswith(('LLAMA_ARG_', 'GGML_', 'CUDA_')) and k not in ['LD_PRELOAD','NVIDIA_TF32_OVERRIDE']}
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=','.join(config['gpu_uuids']))
    if config.get('library_path'):
        env['LD_LIBRARY_PATH'] = config['library_path']
    # Deliberately no unified-memory or managed-memory opt-in.
    return env


def plan(config, case, model_override=None):
    if len(config['gpu_uuids']) != 2 or len(set(config['gpu_uuids'])) != 2:
        raise Refused('Configure two distinct full GPU UUIDs, V100 first, RTX 3060 second')
    for key in ['context_size', 'batch_size', 'ubatch_size', 'output_tokens', 'repetitions', 'warmups']:
        if type(config[key]) is not int or config[key] <= 0:
            raise Refused(f'{key} must be a positive integer')
    if not config['prompt_tokens'] or any(type(n) is not int or n <= 0 for n in config['prompt_tokens']):
        raise Refused('prompt_tokens must be a nonempty list of positive integers')
    if max(config['prompt_tokens']) + config['output_tokens'] + 1 > config['context_size']:
        raise Refused('Prompt plus generation exceeds configured context')
    if config['ubatch_size'] > config['batch_size']:
        raise Refused('ubatch_size exceeds batch_size')
    if case == 'draft' and config['spec_type'] not in ['draft-simple','draft-dflash','draft-dflash2','draft-eagle3','draft-eagle4']:
        raise Refused('Unsupported external draft method')
    if config['ngram_type'] not in ['ngram-simple','ngram-map-k','ngram-map-k4v','ngram-mod','ngram-cache']:
        raise Refused('Unsupported n-gram method')
    ratios = config['layer_ratios'] if case == 'layer' else config['tensor_ratios']
    if len(ratios) != 2 or any(not isinstance(x, (int,float)) or not 0 < x < float('inf') for x in ratios):
        raise Refused('Both split ratios must be positive finite numbers')
    model = model_override or config['models']['control' if case in ['single-rtx','control-v100'] else 'primary']
    if not model:
        raise Refused('A model path must be configured')
    target_gpu = 1 if case == 'single-rtx' else 0
    mode = case if case in ['layer','row','tensor'] else 'none'
    device = 'CUDA0,CUDA1' if mode != 'none' else f'CUDA{target_gpu}'
    override = 'token_embd.weight=CUDA0' if mode != 'none' else f'.*=CUDA{target_gpu}'
    # main-gpu indexes the filtered --device list, while CUDA names stay global.
    args = [config['server'], '--model', model, '--device', device, '--main-gpu', '0',
            '--split-mode', mode, '--gpu-layers', 'all', '--fit', 'off', '--override-tensor', override,
            '--ctx-size', str(config['context_size']), '--batch-size', str(config['batch_size']),
            '--ubatch-size', str(config['ubatch_size']), '--parallel', '1',
            '--cache-type-k', config['cache_type_k'], '--cache-type-v', config['cache_type_v'],
            '--cache-ram', '0', '--flash-attn', config['flash_attention'], '--no-context-shift',
            '--host', '127.0.0.1', '--log-verbosity', '5', '--log-colors', 'off', '--no-log-jsonl']
    if mode != 'none':
        args += ['--tensor-split', ','.join(map(str,ratios))]
    spec = 'none'
    if case == 'draft':
        spec = config['spec_type']
        if not config['models']['draft']:
            raise Refused('External draft path required')
        args += ['--spec-draft-model', config['models']['draft'], '--spec-draft-device', 'CUDA1',
                 '--spec-draft-ngl', 'all', '--spec-draft-override-tensor', '.*=CUDA1',
                 '--spec-draft-type-k', 'f16', '--spec-draft-type-v', 'f16']
    elif case == 'mtp':
        spec = 'draft-mtp'
    elif case == 'ngram':
        spec = config['ngram_type']
    args += ['--spec-type', spec]
    if case in ['draft', 'mtp']:
        args += ['--spec-draft-n-max', str(config['draft_tokens'])]
    if case == 'ngram':
        args += config['ngram_args']
        # Optional flags cannot alter model placement, GPU layers, fit, or memory.
        if len(config['ngram_args']) % 2 or any(not re.fullmatch(r'--spec-ngram-[a-z0-9-]+', k) for k in config['ngram_args'][::2]):
            raise Refused('ngram_args must be --spec-ngram-* / integer pairs')
        if any(not str(v).isdigit() for v in config['ngram_args'][1::2]):
            raise Refused('n-gram argument values must be nonnegative integers')
    result = dict(case=case, model=model, main_argv=args, auxiliary_argv=None,
                  logical_devices={'CUDA0':config['gpu_uuids'][0], 'CUDA1':config['gpu_uuids'][1]},
                  split_mode=mode, speculative_type=spec, expected_gpu_buffers=[0,1] if mode != 'none' or case == 'draft' else [target_gpu],
                  expected_model_loads=2 if case == 'draft' else 1, status='planned_not_executed')
    if case.startswith('aux-'):
        aux_config = dict(config)
        aux_case = 'single-rtx' if case == 'aux-isolated' else 'control-v100'
        result['auxiliary_argv'] = plan(aux_config, aux_case, config['models']['auxiliary'])['main_argv']
        result['auxiliary_gpu'] = 1 if case == 'aux-isolated' else 0
    return result


def placement_proof(text, expected_devices, models=1):
    """Fail closed if this runtime's loader logs cannot prove all weights on CUDA."""
    cpu = re.findall(r'\bCPU(?:_Mapped|_Host)?\s+model buffer size\s*=\s*([0-9.]+)\s*(MiB|GiB|KiB|bytes)', text, re.I)
    if any(float(size) > 0 for size, _ in cpu):
        raise Refused('Loader allocated a nonzero CPU model-weight buffer')
    mapped = re.findall(r'\bCUDA\d+_(?:Mapped|Host)(?:_\w+)?\s+model buffer size\s*=\s*([0-9.]+)\s*(MiB|GiB|KiB|bytes)', text, re.I)
    if any(float(size) > 0 for size, _ in mapped):
        raise Refused('Loader allocated a nonzero mapped host model-weight buffer')
    buffers = [dict(name=n, size=float(s), unit=u) for n,s,u in re.findall(
        r'(\S+)\s+model buffer size\s*=\s*([0-9.]+)\s*(MiB|GiB|KiB|bytes)', text)]
    if any(x['size'] > 0 and not re.fullmatch(r'CUDA\d+', x['name']) for x in buffers):
        raise Refused('Non-CUDA or unrecognized model-weight buffer')
    if any(float(x) > 0 for x in re.findall(r'mapped weights host buffer[^\n]*:\s*([0-9.]+)\s*MiB', text)):
        raise Refused('Mapped host weight allocation reported by allocator')
    offloads = [(int(a),int(b)) for a,b in re.findall(r'offloaded\s+(\d+)/(\d+)\s+layers to GPU', text)]
    if len(offloads) < models or any(a != b or a == 0 for a,b in offloads):
        raise Refused('Loader did not prove every model layer was offloaded')
    cuda = {int(i) for i,size in re.findall(r'\bCUDA(\d+)\s+model buffer size\s*=\s*([0-9.]+)', text) if float(size) > 0}
    if set(expected_devices) != cuda:
        raise Refused('Missing CUDA model-weight allocation on an expected GPU')
    memory_records=[]
    for line in text.splitlines():
        if '"memory":' in line:
            try:
                memory=json.loads(line[line.index('{'):]).get('data',{}).get('memory')
                if memory:
                    memory_records.append(memory)
                    if any(d.get('model', 0) > 0 and d.get('kind') == 'host' for d in memory['devices']):
                        raise Refused('Memory accounting reports host-resident model weights')
            except (ValueError, KeyError):
                continue
    return dict(status='verified_loader_log', offloaded_layers=offloads, cuda_model_buffers=sorted(cuda), cpu_weight_buffers=cpu,
                model_buffers=buffers, memory_accounting=memory_records,
                limitation='Loader allocation evidence; not a kernel-level or bus-transfer trace')


def validate_model(info, expected=TARGET_SHA256):
    if expected != TARGET_SHA256 or info['full_file_sha256'] != TARGET_SHA256:
        raise Refused('Target GGUF SHA-256 differs from the sole fixed research model')
    if Path(info['path']).name != TARGET_NAME or info['size_bytes'] != TARGET_BYTES:
        raise Refused('Target GGUF filename or byte count differs from the fixed model')


def validate_sample(sample, prompt_count, output_count):
    response=sample['response']; timings=response.get('timings',{})
    required=['cache_n','prompt_n','predicted_n','prompt_ms','predicted_ms','prompt_per_second','predicted_per_second']
    if not all(k in timings for k in required):
        raise Refused('Native timing/count fields missing; raw response retained')
    if sample['request'].get('cache_prompt') is not False or timings['cache_n'] != 0:
        raise Refused('Prompt reuse invalidates this sample')
    if timings['prompt_n'] != prompt_count or response.get('tokens_evaluated') != prompt_count:
        raise Refused('Actual processed prompt count differs from exact input token IDs')
    if timings['predicted_n'] != output_count or response.get('tokens_predicted') != output_count:
        raise Refused('Actual output count differs from requested tokens')
    if response.get('truncated') is not False:
        raise Refused('Missing truncation evidence or truncated request')
    if timings.get('draft_n',0) != 0:
        raise Refused('Unexpected speculative decoding tokens')
    for prefix in ['prompt','predicted']:
        ms=timings[prefix+'_ms']; rate=timings[prefix+'_per_second']; n=timings[prefix+'_n']
        if not all(isinstance(v,(int,float)) and math.isfinite(v) and v > 0 for v in [ms,rate]):
            raise Refused('Invalid native timing denominator or rate')
        # This pinned runtime excludes the first output token (sampled during
        # prefill) from the decode timing denominator: n_gen_steps = n_gen - 1.
        steps = n if prefix == 'prompt' else n - 1
        if not math.isclose(rate,steps*1000/ms,rel_tol=0.001,abs_tol=0.02):
            raise Refused('Native timing count/rate/denominator inconsistency')
    return dict(status='qualified',prompt_processed=timings['prompt_n'],output_generated=timings['predicted_n'],decode_steps=timings['predicted_n']-1,
                prompt_cache_reused=timings['cache_n'],tokens_cached_note='Response tokens_cached is end-of-request slot occupancy in this source; timings.cache_n measures reuse.')


def mapped_libraries(pid, directory, label):
    """Hash the actual files mapped by the running process, including dlopen libs."""
    raw=Path(f'/proc/{pid}/maps').read_text()
    (directory/f'maps-{label}.txt').write_text(raw)
    paths=set()
    for line in raw.splitlines():
        fields=line.split(None,5)
        if len(fields)==6 and fields[5].startswith('/') and '.so' in fields[5]:
            if fields[5].endswith(' (deleted)'):
                raise Refused('Process maps a deleted shared library')
            path=Path(fields[5]); stat=path.stat()
            if stat.st_ino != int(fields[4]) or (os.major(stat.st_dev),os.minor(stat.st_dev)) != tuple(int(x,16) for x in fields[3].split(':')):
                raise Refused('Mapped library inode/device differs from pathname')
            paths.add(path.resolve())
    result={str(p):dict(sha256=sha(p),size_bytes=p.stat().st_size) for p in sorted(paths)}
    if not result:
        raise Refused('No mapped library evidence')
    dump(directory/f'libraries-{label}.json',result)
    return result


def get_json(url, payload=None, timeout=180):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data, {'Content-Type':'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        return sock.getsockname()[1]


def gpu_snapshot():
    argv = ['nvidia-smi','--query-gpu=uuid,pci.bus_id,name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks.mem,pstate','--format=csv']
    p = subprocess.run(argv, capture_output=True, text=True, timeout=10, check=True)
    q = subprocess.run(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,process_name,used_memory','--format=csv,noheader'], capture_output=True, text=True, timeout=10, check=True)
    return dict(timestamp=stamp(), gpu_csv=p.stdout, processes_csv=q.stdout)


class Server:
    def __init__(self, argv, env, directory, expected_devices, models=1):
        self.argv, self.env, self.directory = argv, env, directory
        self.expected_devices, self.models = expected_devices, models
        self.proc = None
        self.handle = None
    def start(self, timeout):
        port = free_port()
        self.url = f'http://127.0.0.1:{port}'
        self.directory.mkdir()
        self.argv = self.argv + ['--port',str(port),'--alias',self.directory.parent.name + '-' + self.directory.name]
        dump(self.directory/'launch.json',dict(argv=self.argv, started_at=stamp()))
        self.handle = (self.directory/'server.log').open('wb')
        self.proc = subprocess.Popen(self.argv, env=self.env, stdout=self.handle, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic()+timeout
        while time.monotonic()<deadline:
            if self.proc.poll() is not None:
                raise Refused(f'Server exited with status {self.proc.returncode}; see {self.directory}/server.log')
            try:
                get_json(self.url+'/health', timeout=1)
                text = (self.directory/'server.log').read_text(errors='replace')
                self.proof = placement_proof(text,self.expected_devices,self.models)
                dump(self.directory/'placement.json',self.proof)
                dump(self.directory/'properties.json',get_json(self.url+'/props'))
                return self
            except (urllib.error.URLError, TimeoutError):
                time.sleep(0.2)
        raise Refused('Server startup timeout')
    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            os.killpg(self.proc.pid,signal.SIGTERM)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid,signal.SIGKILL)
                self.proc.wait(timeout=10)
        if self.handle:
            self.handle.close()


def measure(server, tokens, count, config, artifact_path=None):
    payload = dict(prompt=tokens, n_predict=count, temperature=0, seed=config['seed'],
                   cache_prompt=False, ignore_eos=True, stream=False)
    started_at = stamp()
    pending=dict(request=payload,started_at=started_at,status='request_started')
    if artifact_path:dump(artifact_path,pending)
    before = time.perf_counter()
    try:
        response = get_json(server.url+'/completion',payload,config['request_timeout_seconds'])
    except Exception as e:
        pending.update(status='request_failed',finished_at=stamp(),wall_seconds=time.perf_counter()-before,error=str(e))
        if isinstance(e,urllib.error.HTTPError):
            pending['http_status']=e.code
            pending['http_body']=e.read().decode(errors='replace')
        if artifact_path:dump(artifact_path,pending)
        raise
    elapsed = time.perf_counter()-before
    result=dict(request=payload,response=response,wall_seconds=elapsed,started_at=started_at,finished_at=stamp())
    if artifact_path:dump(artifact_path,result)
    if response.get('error'):
        raise Refused('Completion returned error')
    return result


def run(config, planned, out):
    out.mkdir(parents=True,exist_ok=False)
    manifest = dict(started_at=stamp(),status='preflight',config=config,plan=planned,
                    harness_sha256=sha(__file__), measurement_status='not_started')
    dump(out/'run.json',manifest)
    servers=[]; stop=threading.Event(); monitor=None
    try:
        if platform.system() != 'Linux':
            raise Refused('Execution requires the Linux CUDA host; use --execute there')
        if planned['case'] not in config.get('allowed_cases',['single-v100','layer']):
            raise Refused('Case is outside the authorized fixed-model series')
        if planned['speculative_type'] != 'none':
            raise Refused('This controlled series requires speculative decoding off')
        env=environment(config)
        snapshot=gpu_snapshot();dump(out/'gpu-before.json',snapshot)
        if any(uuid in snapshot['processes_csv'] for uuid in config['gpu_uuids']):
            raise Refused('Study GPUs have existing compute processes; no services were stopped')
        models={planned['model']}
        if planned['case']=='draft':models.add(config['models']['draft'])
        if planned['auxiliary_argv']:models.add(config['models']['auxiliary'])
        manifest['models']=[inspect(path, full_hash=True) for path in sorted(models)]
        for info in manifest['models']:
            validate_model(info,config.get('expected_model_sha256'))
        dump(out/'run.json',manifest)
        manifest['server_sha256']=sha(config['server'])
        if config.get('expected_server_sha256') != manifest['server_sha256']:
            raise Refused('Runtime SHA-256 differs from the pinned host configuration; inspect drift and update the pin deliberately')
        version=subprocess.run([config['server'],'--version'],env=env,capture_output=True,text=True,timeout=30)
        help_result=subprocess.run([config['server'],'--help'],env=env,capture_output=True,text=True,timeout=30)
        help_text=help_result.stdout+help_result.stderr
        (out/'server-help.txt').write_text(help_text)
        (out/'server-version.txt').write_text(version.stdout+version.stderr)
        if version.returncode or help_result.returncode:
            raise Refused('Runtime help/version probe failed')
        options={s for s in planned['main_argv'][1:] if s.startswith('--')}
        if planned['auxiliary_argv']:
            options.update(s for s in planned['auxiliary_argv'][1:] if s.startswith('--'))
        missing=sorted(flag for flag in options if flag not in help_text)
        if missing:
            raise Refused('Runtime does not advertise required flags: '+','.join(missing))
        if planned['split_mode']=='tensor' and not re.search(r'split-mode[^\n]*tensor',help_text):
            raise Refused('Runtime does not advertise tensor split; no substitution was made')
        if planned['speculative_type'] not in help_text:
            raise Refused('Runtime does not advertise selected speculation method')
        manifest['environment']={k:env[k] for k in ['CUDA_DEVICE_ORDER','CUDA_VISIBLE_DEVICES','LD_LIBRARY_PATH'] if k in env}
        libs=subprocess.run(['ldd',config['server']],env=env,capture_output=True,text=True,timeout=30)
        (out/'ldd.txt').write_text(libs.stdout+libs.stderr)
        if libs.returncode or 'not found' in libs.stdout+libs.stderr:
            raise Refused('Unresolved shared library in launch environment')
        manifest['shared_libraries']={str(Path(p).resolve()):sha(p) for p in set(re.findall(r'(/\S+)\s+\(0x',libs.stdout)) if Path(p).is_file()}
        corpus=Path(config['corpus_file']).read_text()
        manifest['corpus_sha256']=sha(config['corpus_file'])
        manifest['status']='starting'
        dump(out/'run.json',manifest)
        snapshot=gpu_snapshot();dump(out/'gpu-before-launch.json',snapshot)
        if any(uuid in snapshot['processes_csv'] for uuid in config['gpu_uuids']):
            raise Refused('Study GPU became busy during preflight')
        main=Server(planned['main_argv'],env,out/'main',planned['expected_gpu_buffers'],planned['expected_model_loads'])
        servers.append(main); main.start(config['startup_timeout_seconds'])
        manifest['mapped_libraries_before']=mapped_libraries(main.proc.pid,out/'main','before')
        aux=None
        if planned['auxiliary_argv']:
            aux=Server(planned['auxiliary_argv'],env,out/'auxiliary',[planned['auxiliary_gpu']])
            servers.append(aux);aux.start(config['startup_timeout_seconds'])
        telemetry_errors=[]
        def telemetry():
            with (out/'gpu-telemetry.jsonl').open('w') as f:
                while not stop.is_set():
                    try:
                        observation=gpu_snapshot()
                        allowed={str(s.proc.pid) for s in servers}
                        for line in observation['processes_csv'].splitlines():
                            if any(u in line for u in config['gpu_uuids']) and line.split(',')[0].strip() not in allowed:
                                telemetry_errors.append('Foreign compute process: '+line)
                        f.write(json.dumps(observation)+'\n');f.flush()
                    except Exception as e:
                        telemetry_errors.append(str(e))
                        f.write(json.dumps(dict(timestamp=stamp(),error=str(e)))+'\n')
                    stop.wait(1)
        monitor=threading.Thread(target=telemetry,daemon=True);monitor.start()
        content=corpus
        tokens=get_json(main.url+'/tokenize',dict(content=content,add_special=True))['tokens']
        while len(tokens)<max(config['prompt_tokens']):
            content+=content
            tokens=get_json(main.url+'/tokenize',dict(content=content,add_special=True))['tokens']
        aux_tokens=get_json(aux.url+'/tokenize',dict(content=corpus,add_special=True))['tokens'][:128] if aux else None
        # Warm the auxiliary independently, then keep its workload active across each target request.
        if aux:
            dump(out/'auxiliary-warmup.json',measure(aux,aux_tokens,config['auxiliary_output_tokens'],config))
        rows=[]
        with ThreadPoolExecutor(max_workers=1) as pool:
            for size in config['prompt_tokens']:
                prompt=tokens[:size]
                dump(out/f'prompt-{size}.json',prompt)
                for iteration in range(-config['warmups'],config['repetitions']):
                    aux_stop=threading.Event()
                    aux_started=threading.Event()
                    aux_samples=[]
                    def auxiliary_work():
                        while not aux_stop.is_set():
                            aux_started.set()
                            aux_samples.append(measure(aux,aux_tokens,config['auxiliary_output_tokens'],config))
                    pending=pool.submit(auxiliary_work) if aux else None
                    try:
                        if aux and not aux_started.wait(timeout=5):
                            raise Refused('Auxiliary workload did not start')
                        before_gpu=gpu_snapshot()
                        sample=measure(main,prompt,config['output_tokens'],config,out/f'request-{size}-{iteration}.json')
                        sample['gpu_before']=before_gpu
                        sample['gpu_after']=gpu_snapshot()
                    finally:
                        aux_stop.set()
                        if pending:pending.result()
                    sample.update(prompt_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                                  prompt_target_tokens=size,iteration=iteration,warmup=iteration<0,
                                  auxiliary_samples=aux_samples)
                    if aux:
                        start=dt.datetime.fromisoformat(sample['started_at'])
                        end=dt.datetime.fromisoformat(sample['finished_at'])
                        overlap=sum(max(0,(min(end,dt.datetime.fromisoformat(s['finished_at']))-max(start,dt.datetime.fromisoformat(s['started_at']))).total_seconds()) for s in aux_samples)
                        sample['auxiliary_overlap_wall_seconds']=overlap
                        if overlap<=0:
                            raise Refused('No observed request overlap with auxiliary workload')
                    dump(out/f'request-{size}-{iteration}.json',sample)
                    timings=sample['response'].get('timings',{})
                    sample['qualification']=validate_sample(sample,size,config['output_tokens'])
                    dump(out/f'request-{size}-{iteration}.json',sample)
                    if telemetry_errors:
                        raise Refused('Telemetry/isolated GPU qualification failed: '+str(telemetry_errors))
                    if iteration>=0:
                        rows.append(dict(case=planned['case'],prompt_target_tokens=size,iteration=iteration,
                                         prompt_sha256=sample['prompt_sha256'],wall_seconds=sample['wall_seconds'],
                                         decode_steps=sample['qualification']['decode_steps'],
                                         auxiliary_overlap_wall_seconds=sample.get('auxiliary_overlap_wall_seconds'),**timings))
                        dump(out/'measurements-partial.json',rows)
        # Recheck all logs after work, so late CPU allocations cannot pass qualification.
        for server in servers:
            dump(server.directory/'placement-final.json',placement_proof((server.directory/'server.log').read_text(errors='replace'),server.expected_devices,server.models))
        manifest['mapped_libraries_after']=mapped_libraries(main.proc.pid,out/'main','after')
        if any(manifest['mapped_libraries_after'].get(p)!=info for p,info in manifest['mapped_libraries_before'].items()):
            raise Refused('A mapped library changed during the run')
        if sha(config['server']) != manifest['server_sha256']:
            raise Refused('Runtime changed during the run')
        if any(sha(info['path']) != TARGET_SHA256 for info in manifest['models']):
            raise Refused('Target GGUF changed during the run')
        stop.set()
        monitor.join(timeout=12)
        if monitor.is_alive():
            raise Refused('Telemetry did not terminate cleanly')
        if telemetry_errors:
            raise Refused('Telemetry or GPU isolation failed')
        dump(out/'measurements.json',rows)
        fields=list(dict.fromkeys(k for r in rows for k in r))
        with (out/'measurements.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        manifest.update(status='completed',measurement_status='collected',samples=len(rows))
    except KeyboardInterrupt:
        manifest.update(status='interrupted',measurement_status='not_qualified')
    except Exception as e:
        manifest.update(status='refused' if isinstance(e,Refused) else 'failed',error=str(e),measurement_status='not_qualified')
    finally:
        stop.set()
        if monitor:monitor.join(timeout=12)
        for server in reversed(servers):server.close()
        try:dump(out/'gpu-after.json',gpu_snapshot())
        except Exception as e:manifest['final_gpu_snapshot_error']=str(e)
        manifest['finished_at']=stamp();dump(out/'run.json',manifest)
    print(json.dumps(dict(output=str(out),status=manifest['status'],error=manifest.get('error'))))
    return 0 if manifest['status']=='completed' else 2


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',choices=CASES)
    parser.add_argument('--config',type=Path,default=Path('configs/host.json'))
    parser.add_argument('--model',help='Override target path; use the SAME model for paired comparisons')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    config=json.loads(args.config.read_text())
    planned=plan(config,args.case,args.model)
    if not args.execute:
        print(json.dumps(planned,indent=2));return
    out=args.output or Path('results')/(dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'-'+args.case)
    raise SystemExit(run(config,planned,out))


if __name__=='__main__':
    main()
