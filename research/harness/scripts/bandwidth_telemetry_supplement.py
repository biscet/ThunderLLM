#!/usr/bin/env python3
"""Read-only NVML supplement, armed now and sampled only after inference finishes.

No inference/API/tool tasks and no GPU setting writes. Frozen bandwidth workloads
are unchanged. This adds native PCIe link/traffic data to the wrapper's telemetry.
"""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import time


class Memory(C.Structure):
    _fields_=[('total',C.c_ulonglong),('free',C.c_ulonglong),('used',C.c_ulonglong)]

class Utilization(C.Structure):
    _fields_=[('gpu',C.c_uint),('memory',C.c_uint)]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true')
    p.add_argument('--probe',action='store_true',help='One read-only native sample, not bandwidth workload execution')
    p.add_argument('--start-now',action='store_true',help='Explicit separate transfer series after an operator stop')
    p.add_argument('--output',type=Path)
    p.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1] / 'configs/host.json')
    p.add_argument('--study', type=Path)
    p.add_argument('--stop-file',type=Path)
    args=p.parse_args()
    if not args.execute:print('Plan only; --execute arms post-inference read-only sampling.');return
    if not args.probe and (not args.study or not args.output):
        p.error('Sampling requires --study and --output')
    config=json.loads(args.config.read_text());study=args.study
    def tail():
        path=study/'progress.jsonl'
        if not path.exists():return []
        with path.open('rb') as f:
            f.seek(max(0,path.stat().st_size-16384));lines=f.read().splitlines()
        events=[]
        for line in lines:
            try:events.append(json.loads(line))
            except json.JSONDecodeError:pass
        return events
    if not args.probe and not args.start_now:
        while not any(e.get('event')=='inference_series_complete' for e in tail()):time.sleep(.5)
    nvml=C.CDLL('libnvidia-ml.so.1')
    if nvml.nvmlInit_v2()!=0:raise RuntimeError('NVML init failed')
    handles={}
    for uuid in config['gpu_uuids']:
        h=C.c_void_p();rc=nvml.nvmlDeviceGetHandleByUUID(uuid.encode(),C.byref(h))
        if rc:raise RuntimeError('NVML handle failed '+str(rc))
        handles[uuid]=h
    def scalar(name,handle,*arguments,scale=1):
        value=C.c_uint()
        rc=getattr(nvml,name)(handle,*arguments,C.byref(value))
        return dict(value=value.value/scale if rc==0 else None,returncode=rc)
    def sample():
        rows=[]
        for uuid,h in handles.items():
            memory=Memory();util=Utilization()
            mr=nvml.nvmlDeviceGetMemoryInfo(h,C.byref(memory));ur=nvml.nvmlDeviceGetUtilizationRates(h,C.byref(util))
            rows.append(dict(uuid=uuid,
                power_w=scalar('nvmlDeviceGetPowerUsage',h,scale=1000),
                power_limit_w=scalar('nvmlDeviceGetPowerManagementLimit',h,scale=1000),
                temperature_c=scalar('nvmlDeviceGetTemperature',h,0),
                sm_mhz=scalar('nvmlDeviceGetClockInfo',h,1),memory_mhz=scalar('nvmlDeviceGetClockInfo',h,2),
                pcie_generation=scalar('nvmlDeviceGetCurrPcieLinkGeneration',h),
                pcie_width=scalar('nvmlDeviceGetCurrPcieLinkWidth',h),
                pcie_tx_native_kb_s=scalar('nvmlDeviceGetPcieThroughput',h,0),
                pcie_rx_native_kb_s=scalar('nvmlDeviceGetPcieThroughput',h,1),
                vram_bytes=memory.used if mr==0 else None,vram_returncode=mr,
                utilization_gpu=util.gpu if ur==0 else None,utilization_memory=util.memory if ur==0 else None,
                utilization_returncode=ur))
        return dict(unix=time.time(),monotonic_ns=time.monotonic_ns(),gpus=rows)
    if args.probe:print(json.dumps(sample()));nvml.nvmlShutdown();return
    target=args.output;target.mkdir(parents=True,exist_ok=True)
    started=time.time();name='nvml-supplement-'+str(int(started));path=target/(name+'.jsonl')
    header=dict(event='instrumentation_manifest',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        main_manifest=json.loads((study/'active-manifest.json').read_text()),started_unix=started,
        cadence_seconds=1,policy='Read-only native NVML polling after inference only; no changes to frozen transfer workload',
        start_policy='explicit_after_operator_stop' if args.start_now else 'after_full_inference_series',
        units='NVML native KB/s traffic values, not converted to logical transfer bandwidth')
    (target/(name+'-source.py')).write_bytes(Path(__file__).read_bytes())
    with path.open('x') as log:
        log.write(json.dumps(header)+'\n');log.flush()
        while True:
            log.write(json.dumps(sample())+'\n');log.flush()
            if args.stop_file and args.stop_file.exists():break
            events=tail()
            if any(e.get('unix',0)>=started and (e.get('event')=='runner_stopped' or e.get('event')=='phase_complete' and e.get('phase')=='all') for e in events):break
            if time.time()-started>3600:raise RuntimeError('Bandwidth telemetry exceeded one-hour post-inference window')
            time.sleep(1)
    nvml.nvmlShutdown();print(str(path),flush=True)

if __name__=='__main__':main()
