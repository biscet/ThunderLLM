#!/usr/bin/env python3
"""Separate, explicitly executed CUDA transfer series, without model loading."""
import argparse
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import threading

from bench import Refused, dump, environment, gpu_snapshot, mapped_libraries, sha, stamp


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[1] / 'configs/host.json')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--nvcc', default='nvcc', help='CUDA compiler supporting SM70 and SM86')
    args=parser.parse_args()
    if not args.execute:
        print(json.dumps(dict(status='planned_not_executed',buffer_bytes=268435456,copies=8,warmups=1,repetitions=10,
            modes=['h2d_both','d2h_both','h2d0_d2h1','d2h0_h2d1','host_staged_opposite'],sizes_mib=[16,64,256])));return
    if args.output is None:
        parser.error('--execute requires --output')
    base=args.output;base.mkdir(parents=True,exist_ok=True)
    if (base/'run.json').exists() and json.loads((base/'run.json').read_text()).get('status','').startswith('completed'):
        print(json.dumps(dict(status='already_completed',output=str(base))));return
    previous={}
    for path in sorted(base.glob('attempt-*/stdout.jsonl')):
        for line in path.read_text().splitlines():
            try:item=json.loads(line)
            except json.JSONDecodeError:continue
            if item.get('event')=='sample' and not item.get('warmup',True) and item.get('status')=='completed':
                key=(item['mode'],item['buffer_mib'],item['repeat']);previous.setdefault(key,item)
    out=base/f'attempt-{len(list(base.glob("attempt-*")))+1:03d}';out.mkdir()
    config=json.loads(args.config.read_text());env=environment(config)
    env['THUNDERLLM_BW_SKIP']=''.join(','+':'.join(map(str,key))+',' for key in sorted(previous))
    report=dict(started_at=stamp(),status='preflight',config=config,source_sha256=sha(Path(__file__).with_suffix('.cu')),
                wrapper_sha256=sha(__file__),bandwidth_unit='decimal GB/s',clock='host steady_clock',
                host_staging='Two simultaneous opposite two-leg host-staged logical transfers; not direct P2P',
                data_validation='Full destination buffer checked after every trial outside timed window')
    dump(out/'run.json',report)
    child=None;monitor=None;watchdog=None;stop=threading.Event();telemetry_errors=[];records=[]
    try:
        before=gpu_snapshot();dump(out/'gpu-before.json',before)
        visible = {r['uuid'].strip() for r in csv.DictReader(before['gpu_csv'].splitlines())}
        if len(set(config['gpu_uuids'])) != 2 or not set(config['gpu_uuids']).issubset(visible):
            raise Refused('Configure the two distinct full UUIDs present in NVIDIA inventory')
        if any(u in before['processes_csv'] for u in config['gpu_uuids']):
            raise Refused('Bandwidth series requires idle GPUs')
        binary=out/'bandwidth'
        nvcc=args.nvcc
        compile_argv=[nvcc,'-O3','-std=c++17','--cudart','shared','-Xcompiler','-pthread',
            '-gencode=arch=compute_70,code=sm_70','-gencode=arch=compute_86,code=sm_86',
            str(Path(__file__).with_suffix('.cu')),'-o',str(binary)]
        report['compile_argv']=compile_argv
        with (out/'compile.txt').open('w') as log:
            compiled=subprocess.run(compile_argv,stdout=log,stderr=subprocess.STDOUT)
        report['compile_returncode']=compiled.returncode
        if compiled.returncode:raise Refused('Bandwidth compilation failed')
        (out/'compiler-version.txt').write_text(subprocess.check_output([nvcc,'--version'],text=True))
        report['binary_sha256']=sha(binary)
        before_launch=gpu_snapshot();dump(out/'gpu-before-launch.json',before_launch)
        if any(u in before_launch['processes_csv'] for u in config['gpu_uuids']):raise Refused('GPU became busy during compilation')
        report['environment']={k:env[k] for k in ['CUDA_DEVICE_ORDER','CUDA_VISIBLE_DEVICES','LD_LIBRARY_PATH'] if k in env}
        dump(out/'run.json',report)
        def telemetry():
            with (out/'gpu-telemetry.jsonl').open('w') as log:
                while not stop.is_set():
                    try:
                        item=gpu_snapshot()
                        for line in item['processes_csv'].splitlines():
                            if any(u in line for u in config['gpu_uuids']) and line.split(',')[0].strip()!=str(child.pid):
                                telemetry_errors.append('Foreign compute process: '+line)
                        log.write(json.dumps(item)+'\n');log.flush()
                    except Exception as e:telemetry_errors.append(str(e))
                    stop.wait(1)
        with (out/'stderr.txt').open('w') as err, (out/'stdout.jsonl').open('w') as raw:
            child=subprocess.Popen([str(binary.resolve())],env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                   stderr=err,text=True,bufsize=1,start_new_session=True)
            def timed_out():
                telemetry_errors.append('Bandwidth process exceeded 1800-second deadline')
                if child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
            watchdog=threading.Timer(1800,timed_out);watchdog.start()
            monitor=threading.Thread(target=telemetry,daemon=True);monitor.start()
            for line in child.stdout:
                raw.write(line);raw.flush();record=json.loads(line);records.append(record)
                if record['event']=='ready':
                    report['mapped_libraries_before']=mapped_libraries(child.pid,out,'before')
                    child.stdin.write('go\n');child.stdin.flush()
                elif record['event']=='finished':
                    report['mapped_libraries_after']=mapped_libraries(child.pid,out,'after')
                    child.stdin.write('done\n');child.stdin.flush()
            report['returncode']=child.wait(timeout=15)
        stop.set();monitor.join(timeout=12)
        report['telemetry_errors']=telemetry_errors
        if report['returncode'] or telemetry_errors:raise Refused('Bandwidth execution, correctness or isolation failed')
        if not any(x['event']=='finished' for x in records):raise Refused('No finished marker')
        if any(report['mapped_libraries_after'].get(p)!=v for p,v in report['mapped_libraries_before'].items()):
            raise Refused('Bandwidth mapped library drift')
        samples=list(previous.values())+[x for x in records if x['event']=='sample' and not x.get('warmup',True) and x['status']=='completed']
        if len(samples)!=150 or len({(x['mode'],x['buffer_mib'],x['repeat']) for x in samples})!=150:
            raise Refused('Shared bandwidth matrix incomplete or duplicated')
        dump(out/'measurements.json',samples)
        dump(base/'measurements.json',samples)
        with (out/'measurements.csv').open('w',newline='') as f:
            fields=list(dict.fromkeys(k for x in samples for k in x));writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader();writer.writerows(samples)
        modes=[x for x in records if x['event']=='mode_status']
        report.update(status='completed_with_unsupported' if modes else 'completed',samples=len(samples),mode_statuses=modes)
        report['completed_before_resume']=len(previous)
        dump(base/'run.json',report)
        if any(x.get('status')=='failed' for x in records):raise Refused('A transfer mode failed; raw diagnostics retained')
    except KeyboardInterrupt:
        report.update(status='interrupted',error='Operator interruption')
    except Exception as e:
        report.update(status='refused' if isinstance(e,Refused) else 'failed',error=str(e))
    finally:
        stop.set()
        if watchdog:watchdog.cancel()
        if monitor:monitor.join(timeout=12)
        if child and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)
        try:dump(out/'gpu-after.json',gpu_snapshot())
        except Exception as e:report['gpu_after_error']=str(e)
        report['finished_at']=stamp();dump(out/'run.json',report)
    print(json.dumps(dict(output=str(out),status=report['status'],error=report.get('error'))))
    raise SystemExit(0 if report['status'].startswith('completed') else 2)


if __name__=='__main__':main()
