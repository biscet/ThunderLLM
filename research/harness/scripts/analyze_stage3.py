#!/usr/bin/env python3
"""Offline Stage-3 exports. No local model calls and no invented missing values."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics


def read(p): return json.loads(p.read_text())


def dump(p,d): p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def quantile(x,q):
    a=sorted(x);position=(len(a)-1)*q;i=int(position);j=min(i+1,len(a)-1)
    return a[i]+(a[j]-a[i])*(position-i)


def stats(values):
    a=[float(x) for x in values if x is not None and math.isfinite(x)]
    if not a:return dict(n=0,median=None,min=None,max=None,iqr=None,mad=None)
    m=statistics.median(a)
    return dict(n=len(a),median=m,min=min(a),max=max(a),
        iqr=quantile(a,.75)-quantile(a,.25) if len(a)>1 else None,
        mad=statistics.median(abs(x-m) for x in a) if len(a)>1 else None,
        note='Single observation, not a stable performance estimate' if len(a)==1 else 'Descriptive within this cohort; repetitions share fixed historical contexts')


def numeric(value):
    try:return float(value.strip().split()[0])
    except (ValueError,AttributeError,IndexError):return None


def telemetry(study):
    path=study/'gpu-telemetry.jsonl';rows=[]
    if not path.exists():return rows
    for line in path.read_text().splitlines():
        try:d=json.loads(line)
        except json.JSONDecodeError:continue
        for raw in csv.DictReader(d['gpu_csv'].splitlines()):
            raw={k.strip():v.strip() for k,v in raw.items()}
            def get(prefix):return next((numeric(v) for k,v in raw.items() if k.startswith(prefix)),None)
            rows.append(dict(monotonic=d['monotonic'],unix=d['unix'],uuid=raw['uuid'],
                power_w=get('power.draw'),vram_mib=get('memory.used'),temperature_c=get('temperature.gpu'),
                sm_mhz=get('clocks.current.sm'),memory_mhz=get('clocks.current.memory'),utilization_pct=get('utilization.gpu')))
    return rows


def energy_window(rows,start,end):
    """Interpolate endpoints only across observed <=3 s telemetry intervals."""
    by=defaultdict(list)
    for row in rows:by[row['uuid']].append(row)
    result={}
    for uuid,raw in by.items():
        raw=sorted(raw,key=lambda r:r['monotonic']);joules=0;covered=0;bad=False
        for a,b in zip(raw,raw[1:]):
            x,y=a['monotonic'],b['monotonic'];left=max(start,x);right=min(end,y)
            if right<=left:continue
            if y-x>3 or a['power_w'] is None or b['power_w'] is None:bad=True;continue
            p=lambda t:a['power_w']+(b['power_w']-a['power_w'])*(t-x)/(y-x)
            joules+=(p(left)+p(right))/2*(right-left);covered+=right-left
        peak=[r['vram_mib'] for r in raw if start<=r['monotonic']<=end and r['vram_mib'] is not None]
        qualified=not bad and math.isclose(covered,end-start,abs_tol=.001)
        result[uuid]=dict(energy_j=joules if qualified else None,peak_vram_mib=max(peak) if peak else None,
            power_coverage_seconds=covered,reason=None if qualified else 'Missing boundary coverage or gap >3s; not imputed')
    return result


def write_csv(path,rows):
    if not rows:path.write_text('');return
    keys=sorted(set().union(*(r.keys() for r in rows)))
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})


def missing_long_conditions(study, config, interruption_reason, events):
    """Separate unstarted conditions, admission skips and interrupted closure."""
    skips={e['label']:e for e in events if e.get('event')=='not_started_time_budget'}
    missing=[]
    for n in config['long_input_lengths']:
        for rep in range(3):
            for case in ['single-v100','layer']:
                directory=study/'long'/f'n-{n}'/f'repeat-{rep}-{case}'
                if (directory/'terminal.json').exists():continue
                request=directory/'request/result.json'
                row=dict(phase='long',input_tokens=n,repeat=rep,case=case)
                if request.exists():
                    observed=read(request)
                    row.update(status='attempted_not_qualified',request_status=observed['status'],
                        reason='Request attempted but closing qualification is absent; '+interruption_reason)
                else:
                    skip=skips.get(f'long-pair-{n}-repeat-{rep}') or skips.get(f'long-{n}-{case}-repeat-{rep}')
                    row.update(status='not_started',reason='Prospective time-admission rule' if skip else interruption_reason)
                    if skip:row['admission_decision']=skip
                missing.append(row)
    return missing


def analyze(study, output, config_path, selection_path):
    study = Path(study)
    out = Path(output)
    if out.resolve().is_relative_to(study.resolve()):
        raise ValueError('Choose an output directory outside the raw study.')
    out.mkdir(parents=True,exist_ok=True)
    gpu=telemetry(study);write_csv(out/'gpu-telemetry.csv',gpu)
    rows=[];trajectories=[];outcomes=[]
    for p in sorted(study.glob('replay/block-*/*/turn-*/result.json'))+sorted(study.glob('long/n-*/repeat-*/request/result.json')):
        d=read(p);d['path']=str(p.relative_to(study));t=d.pop('timings',{})
        d.update(native_timings=t)
        runtime=study/d['runtime_directory']/'runtime-qualification.json'
        qualification=read(runtime) if runtime.exists() else dict(status='missing')
        d['runtime_qualification']=qualification['status']
        d['qualified']=d['status']=='native_qualified' and qualification['status']=='qualified'
        d['runtime_errors']=qualification.get('errors',[])
        prefix=p.parent/'prefix-reuse.json'
        if prefix.exists():
            d['prefix_reuse']={k:v for k,v in read(prefix).items() if k not in ['new_generated_tokens','historical_continuation_after_previous_input']}
        if 'finished_monotonic' in d:
            e=energy_window(gpu,d['started_monotonic'],d['finished_monotonic']);d['gpu_energy_vram']=e
            energies=[x['energy_j'] for x in e.values()]
            d['both_boards_energy_j']=sum(energies) if len(energies)==2 and all(x is not None for x in energies) else None
        else:d['both_boards_energy_j']=None
        d['prefill_seconds']=t.get('prompt_ms',0)/1000 if 'prompt_ms' in t else None
        d['decode_seconds']=t.get('predicted_ms',0)/1000 if 'predicted_ms' in t else None
        rows.append(d)
    for p in study.glob('replay/block-*/*/trajectory.json'):
        d=read(p);d['path']=str(p.relative_to(study))
        runtime=read(p.parent.parent/'runtime/runtime-qualification.json')
        d['runtime_qualification']=runtime['status'];trajectories.append(d)
    groups=defaultdict(list);diagnostic_groups=defaultdict(list)
    for r in rows:
        key=(r['phase'],r['case'],r.get('trace'),r.get('reuse_mode'),r.get('turn'),r['input_tokens'],r.get('kv_type','f16'))
        if not r['qualified'] and r['status']=='native_qualified':diagnostic_groups[key].append(r)
        if r['qualified']:groups[key].append(r)
    summaries=[];diagnostic_summaries=[]
    metrics=['wall_seconds','processed_prefill_tokens','cached_tokens','cache_hit_ratio','prefill_tps','decode_tps','prefill_seconds','decode_seconds','both_boards_energy_j']
    for key,group in sorted(groups.items(),key=lambda x:str(x[0])):
        phase,case,trace,mode,turn,n,kv=key
        summaries.append(dict(phase=phase,case=case,trace=trace,reuse_mode=mode,turn=turn,input_tokens=n,kv_type=kv,
            runtime_blocks=len(set(r['runtime_directory'] for r in group)),metrics={m:stats([r.get(m) for r in group]) for m in metrics}))
    for key,group in sorted(diagnostic_groups.items(),key=lambda x:str(x[0])):
        phase,case,trace,mode,turn,n,kv=key
        diagnostic_summaries.append(dict(phase=phase,case=case,trace=trace,reuse_mode=mode,turn=turn,input_tokens=n,kv_type=kv,
            accepted_into_primary=False,runtime_blocks=len(set(r['runtime_directory'] for r in group)),
            metrics={m:stats([r.get(m) for r in group]) for m in metrics}))
    for p in sorted(study.glob('long/n-*/repeat-*/terminal.json')):
        outcomes.append(dict(path=str(p.relative_to(study)),**read(p)))
    config=read(config_path)
    worker=read(study/'worker-final.json') if (study/'worker-final.json').exists() else {}
    interruption_reason='Infrastructure failure: '+worker['error'] if worker.get('status')=='failed_partial' else 'Time-admission rule or earlier stop; see progress.jsonl'
    if worker.get('telemetry_errors'):
        interruption_reason='Telemetry monitor stopped the worker: '+worker['telemetry_errors'][0]
    events=[json.loads(x) for x in (study/'progress.jsonl').read_text().splitlines()] if (study/'progress.jsonl').exists() else []
    missing=missing_long_conditions(study,config,interruption_reason,events)
    selection=read(selection_path)
    for block,case in enumerate(['single-v100','layer','layer','single-v100','single-v100','layer']):
        for trace in selection['traces']:
            for turn in range(3):
                if not any(r['phase']=='replay' and r.get('block')==block and r.get('trace')==trace['id'] and r.get('turn')==turn for r in rows):
                    missing.append(dict(phase='replay',block=block,case=case,trace=trace['id'],turn=turn,status='not_started',reason=interruption_reason))
    for block,case in [(6,'layer'),(7,'single-v100')]:
        for trace in selection['traces']:
            for turn in range(3):
                if not any(r['phase']=='replay' and r.get('block')==block and r.get('trace')==trace['id'] and r.get('turn')==turn for r in rows):
                    missing.append(dict(phase='optional_cold_replay',block=block,case=case,trace=trace['id'],turn=turn,status='not_started',reason=interruption_reason))
    summary=dict(stage='Stage 3 — Targeted Investigation',samples=len(rows),qualified_samples=sum(r['qualified'] for r in rows),
        study_status=worker.get('status','unknown'),infrastructure_error=worker.get('error'),
        cells=summaries,diagnostic_cells=diagnostic_summaries,trajectories=trajectories,outcomes=outcomes,uncompleted=missing,
        profiling=read(study/'profiling.json') if (study/'profiling.json').exists() else dict(status='not_reached'),
        limitations=['Replay is historical-context inference, not new autonomous task solving or coding quality.',
            'Trace selection and source cohort are described by the supplied replay selection.',
            'New responses differ from archived histories; actual reusable prefixes are exported, not assumed.',
            'Q8_0 KV long-context cells are separate from all previous F16 results.',
            'Use separate profiler evidence for kernel, transfer or synchronization attribution.',
            'Board energy includes both GPUs, approximate sampled power; not wall-socket energy.',
            'Allocated context and actual processed input are exported separately.'])
    dump(out/'samples.json',rows);write_csv(out/'samples.csv',rows)
    dump(out/'summary.json',summary);dump(out/'uncompleted.json',missing);write_csv(out/'trajectories.csv',trajectories)
    flat=[]
    for cell in summaries:
        labels={k:v for k,v in cell.items() if k!='metrics'}
        for metric,values in cell['metrics'].items():flat.append(dict(**labels,metric=metric,**values))
    write_csv(out/'statistics.csv',flat)
    flat=[]
    for cell in diagnostic_summaries:
        labels={k:v for k,v in cell.items() if k!='metrics'}
        for metric,values in cell['metrics'].items():flat.append(dict(**labels,metric=metric,**values))
    write_csv(out/'diagnostic-statistics.csv',flat)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--selection', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.study, args.output, args.config, args.selection)
    print(json.dumps({key: result[key] for key in ('samples', 'qualified_samples')}))
