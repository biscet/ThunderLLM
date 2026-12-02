#!/usr/bin/env python3
"""Offline, reproducible exports/statistics/figures from stage-2 raw evidence.

Requires numpy, scipy, matplotlib only on the analysis machine. No model calls.
No smoke/warmup data enter measurement tables. Missing native counters stay null.
"""
import argparse
import bisect
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from stage2_evidence import declared_gaps,GAP

COLORS={'single-v100':'#175d8d','layer':'#b24b23'}
LABELS={'single-v100':'A: V100','layer':'B: V100 + RTX (3:1)'}


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def read(path):return json.loads(path.read_text())


def terminal(parent):
    paths=[p for p in sorted(parent.glob('attempt-*/result.json')) if read(p).get('terminal')]
    if len(paths)>1:raise ValueError('Duplicate terminal observations for '+str(parent))
    return (paths[0],read(paths[0])) if paths else (None,None)


def runtime_audit(parent,gaps):
    launches=[]
    for p in sorted(parent.glob('runtime-attempts/attempt-*')):
        launch=p/'runtime/launch.json'
        if not launch.exists():continue
        identity=read(p/'runtime/process-identity.json') if (p/'runtime/process-identity.json').exists() else None
        final=read(p/'runtime-qualification.json') if (p/'runtime-qualification.json').exists() else None
        launches.append(dict(path=p,start=dt.datetime.fromisoformat(read(launch)['started_at']).timestamp(),
            end=dt.datetime.fromisoformat(final['finished_at']).timestamp() if final else None,identity=identity,qualification=final,
            declared_gap=gaps.get(str(p))))
    return launches


def qualify_window(launches,start,end,study):
    matches=[x for x in launches if x['start']<=start and (x['end'] is None or end<=x['end'])]
    if not matches:return dict(runtime_qualification='unavailable',runtime_evidence=None)
    launch=matches[-1];q=launch['qualification']
    gap=launch['declared_gap']
    return dict(runtime_qualification=gap['status'] if gap else q['status'] if q else 'running_provisional',
                runtime_original_qualification=q['status'] if q else None,
                runtime_evidence_gap=gap['limitation'] if gap else None,
                runtime_evidence=str(launch['path'].relative_to(study)),
                runtime_pid=launch['identity']['pid'] if launch['identity'] else None)


def quantile(values,p):return float(np.quantile(values,p,method='linear'))


def describe(values):
    values=[float(x) for x in values if x is not None and np.isfinite(x)]
    if not values:return dict(n=0,median=None,mean=None,min=None,max=None,iqr=None,mad=None,p90=None,median_bootstrap95=None)
    median=statistics.median(values)
    ci=None
    if len(values)>=6:
        rng=np.random.default_rng(20261125);samples=rng.choice(values,(10000,len(values)),replace=True)
        boot=np.median(samples,axis=1);ci=[quantile(boot,.025),quantile(boot,.975)]
    return dict(n=len(values),median=median,mean=statistics.mean(values),min=min(values),max=max(values),
        iqr=quantile(values,.75)-quantile(values,.25),mad=statistics.median(abs(x-median) for x in values),
        sample_std=statistics.stdev(values) if len(values)>1 else None,
        cv_pct=100*statistics.stdev(values)/statistics.mean(values) if len(values)>1 and statistics.mean(values)!=0 else None,
        p90=quantile(values,.9),median_bootstrap95=ci,
        uncertainty_note='Descriptive repeat bootstrap conditional on observed execution blocks; small-n P90 is unstable. See cohort/block coverage.')


def table(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def export_gpu_timeseries(study,out,controlled,sessions,uuids):
    rows=[]
    for kind,observations in [('controlled',controlled),('agents',sessions)]:
        for path in sorted((study/kind).glob('block-*/runtime-attempts/attempt-*/gpu-telemetry.jsonl')):
            block_path=path.parents[2];block_name=block_path.name
            block=int(block_name.split('-')[1]);case=block_name.split('-',2)[2]
            intervals=[]
            for r in observations:
                if r['block']!=block:continue
                if kind=='controlled':
                    # Raw result timestamps are source-native and not rounded CSV wall.
                    start=dt.datetime.fromisoformat(r['started_at']).timestamp() if r.get('started_at') else None
                    end=dt.datetime.fromisoformat(r['finished_at']).timestamp() if r.get('finished_at') else None
                else:start=r.get('started_unix');end=r.get('finished_unix')
                if start is not None and end is not None:intervals.append((start,end,r['index']))
            intervals.sort();starts=[x[0] for x in intervals]
            for line in path.read_text().splitlines():
                item=json.loads(line);timestamp=item.get('unix') or dt.datetime.fromisoformat(item['timestamp']).timestamp()
                index=bisect.bisect_right(starts,timestamp)-1
                slot=intervals[index][2] if index>=0 and timestamp<=intervals[index][1] else None
                links={}
                for link in (item.get('pcie_link_csv') or '').splitlines():
                    values=[x.strip() for x in link.split(',')]
                    if len(values)==3:links[values[0]]=values[1:]
                for gpu in csv.DictReader(item['gpu_csv'].splitlines(),skipinitialspace=True):
                    uuid=gpu['uuid'].strip();traffic=item.get('pcie_throughput',{}).get(uuid,{})
                    rows.append(dict(series=kind,block=block,case=case,runtime=str(path.parent.relative_to(study)),
                        utc=item['timestamp'],unix=timestamp,measurement_index=slot,
                        period='retained_measurement' if slot is not None else 'warmup_or_between_measurements',
                        logical_gpu=uuids.index(uuid) if uuid in uuids else None,**gpu,
                        pcie_generation=links.get(uuid,[None,None])[0],pcie_width=links.get(uuid,[None,None])[1],
                        nvml_tx_raw=traffic.get('tx_kib_s'),nvml_rx_raw=traffic.get('rx_kib_s'),
                        nvml_tx_returncode=traffic.get('tx_kib_s_returncode'),nvml_rx_returncode=traffic.get('rx_kib_s_returncode'),
                        nvml_units='native NVML KB/s, no binary/decimal conversion',
                        evidence=str(path.relative_to(study))))
    table(out/'gpu-telemetry.csv',rows)
    return len(rows)


def number(value):
    try:return float(str(value).strip().split()[0])
    except (ValueError,IndexError):return None


def telemetry(path):
    output={}
    for line in path.read_text().splitlines():
        try:item=json.loads(line)
        except json.JSONDecodeError:continue
        timestamp=item.get('unix') or dt.datetime.fromisoformat(item['timestamp']).timestamp()
        for row in csv.DictReader(item['gpu_csv'].splitlines(),skipinitialspace=True):
            uuid=row['uuid'].strip();converted={k.split(' [')[0].strip():number(v) for k,v in row.items() if k not in ['uuid','name','pci.bus_id','pstate']}
            output.setdefault(uuid,[]).append(dict(unix=timestamp,**converted))
    return output


def gpu_metrics(samples,start,end,uuids):
    result={};energies=[]
    for i,uuid in enumerate(uuids):
        values=samples.get(uuid,[])
        between=[x for x in values if start<=x['unix']<=end]
        for key,label in [('memory.used','vram_mib'),('utilization.gpu','util_pct'),('temperature.gpu','temperature_c'),
                          ('clocks.current.sm','sm_mhz'),('clocks.current.memory','memory_mhz'),('power.draw','power_w')]:
            alias={'clocks.current.sm':'clocks.sm','clocks.current.memory':'clocks.mem'}
            numbers=[x.get(key,x.get(alias.get(key,''))) for x in between]
            numbers=[n for n in numbers if n is not None]
            for stat,fn in [('min',min),('max',max),('median',statistics.median)]:
                result[f'gpu{i}_{label}_{stat}']=fn(numbers) if numbers else None
        power=[(x['unix'],x.get('power.draw')) for x in values if x.get('power.draw') is not None]
        energy=None;max_gap=None
        if len(power)>=2 and power[0][0]<=start and power[-1][0]>=end:
            internal=[(t,p) for t,p in power if start<t<end]
            times=np.array([start,*[t for t,p in internal],end])
            watts=np.interp(times,[t for t,p in power],[p for t,p in power])
            raw_times=[t for t,p in power]
            left=max(0,bisect.bisect_right(raw_times,start)-1)
            right=min(len(power)-1,bisect.bisect_left(raw_times,end))
            support_times=raw_times[left:right+1]
            max_gap=float(np.max(np.diff(support_times))) if len(support_times)>=2 else None
            if max_gap is not None and max_gap<=3:energy=float(np.trapezoid(watts,times))
        result[f'gpu{i}_energy_joules']=energy;result[f'gpu{i}_energy_max_sample_gap_seconds']=max_gap
        energies.append(energy)
    result['gpu_energy_joules']=sum(energies) if all(x is not None for x in energies) else None
    return result


def collect(study,manifest):
    controlled=[];sessions=[];turns=[];tools=[];missing=[]
    gaps=declared_gaps(study,manifest)
    config=manifest['config'];uuids=config['gpu_uuids']
    for b in manifest['controlled_blocks']:
        parent=study/'controlled'/f'block-{b["block"]}-{b["case"]}'
        launches=runtime_audit(parent,gaps)
        telemetry_files=sorted(parent.glob('runtime-attempts/attempt-*/gpu-telemetry.jsonl'))
        ts={}
        for p in telemetry_files:
            for uuid,records in telemetry(p).items():ts.setdefault(uuid,[]).extend(records)
        for i,w in enumerate(b['workloads']):
            p,r=terminal(parent/f'workload-{i:03d}')
            if r is None:missing.append(f'controlled/{b["block"]}/{i}');continue
            row=dict(block=b['block'],case=b['case'],index=i,status=r['status'],**w,evidence=str(p.relative_to(study)))
            raw=read(p.parent/'raw.json') if (p.parent/'raw.json').exists() else {}
            for k in ['wall_seconds','error']:row[k]=r.get(k)
            if row['wall_seconds'] is None:row['wall_seconds']=raw.get('wall_seconds')
            native=r.get('timings') or raw.get('response',{}).get('timings',{})
            row.update(actual_input_tokens=native.get('prompt_n'),cached_tokens=native.get('cache_n'),
                       actual_generated_tokens=native.get('predicted_n'),prefill_seconds=native.get('prompt_ms',0)/1000 if native else None,
                       decode_seconds=native.get('predicted_ms',0)/1000 if native else None,
                       prefill_tps=native.get('prompt_per_second'),decode_tps=native.get('predicted_per_second'))
            started=r.get('started_at') or raw.get('started_at');finished=r.get('finished_at') or raw.get('finished_at')
            row['started_at']=started;row['finished_at']=finished
            if started and finished:
                start=dt.datetime.fromisoformat(started).timestamp();end=dt.datetime.fromisoformat(finished).timestamp()
                row.update(gpu_metrics(ts,start,end,uuids));row.update(qualify_window(launches,start,end,study))
            controlled.append(row)
    for b in manifest['agent_blocks']:
        parent=study/'agents'/f'block-{b["block"]}-{b["case"]}'
        launches=runtime_audit(parent,gaps)
        ts={}
        for p in sorted(parent.glob('runtime-attempts/attempt-*/gpu-telemetry.jsonl')):
            for uuid,records in telemetry(p).items():ts.setdefault(uuid,[]).extend(records)
        for i,w in enumerate(b['sessions']):
            p,r=terminal(parent/f'session-{i:03d}')
            if r is None:missing.append(f'agents/{b["block"]}/{i}');continue
            row={k:v for k,v in r.items() if k not in ['tool_spans','validation','inter_request_spans','traceback','terminal']}
            row.update(block=b['block'],case=b['case'],index=i,task=w['task'],repeat=w['repeat'],evidence=str(p.relative_to(study)))
            row.update(quality_score=r.get('validation',{}).get('quality_score'),functional_pass_rate=r.get('validation',{}).get('functional_pass_rate'))
            row['requested_tool_calls']=r.get('tool_calls')
            row['executed_tool_calls']=len(r.get('tool_spans',[]))
            row['tool_calls']=row['executed_tool_calls']
            row['length_limited_turns']=0;row['invalid_argument_calls']=0
            if r.get('started_unix') and r.get('finished_unix'):
                row.update(gpu_metrics(ts,r['started_unix'],r['finished_unix'],uuids))
                row.update(qualify_window(launches,r['started_unix'],r['finished_unix'],study))
            native=[];unknown_model_wall=False;previous_message_count=0;context_lengths=[];post_tool_native=[];last_finish=None
            for t in sorted(p.parent.glob('model-*/turn.json')):
                tr=read(t);timings=tr.get('timings') or {};usage=tr.get('usage') or {}
                if 'inference_started_unix' in tr:last_finish=tr.get('finish_reason')
                forwarded_path=t.parent/'forwarded-request.json'
                forwarded=read(forwarded_path) if forwarded_path.exists() else {}
                messages=forwarded.get('messages',[])
                after_tool=any(m.get('role')=='tool' for m in messages[previous_message_count:])
                if messages:previous_message_count=len(messages)
                if usage.get('prompt_tokens') is not None:context_lengths.append(usage['prompt_tokens'])
                if timings and after_tool:post_tool_native.append(timings)
                if 'inference_started_unix' in tr and tr.get('wall_seconds') is None:unknown_model_wall=True
                row['length_limited_turns']+=tr.get('finish_reason')=='length'
                for call in tr.get('tool_calls',[]):
                    try:json.loads(call['arguments'])
                    except (ValueError,KeyError):row['invalid_argument_calls']+=1
                if timings:native.append(timings)
                turns.append(dict(task=w['task'],case=b['case'],block=b['block'],session_index=i,
                    model_turn=tr['index'],status=tr['status'],input_tokens=usage.get('prompt_tokens'),
                    inference_forwarded='inference_started_unix' in tr,
                    follows_tool_result=after_tool,
                    processed_prefill_tokens=timings.get('prompt_n'),cached_tokens=timings.get('cache_n'),
                    generated_tokens=usage.get('completion_tokens'),reasoning_tokens=tr.get('reasoning_tokens'),
                    tool_argument_tokens=tr.get('tool_argument_tokens'),final_answer_tokens=tr.get('final_answer_tokens'),
                    prefill_seconds=timings['prompt_ms']/1000 if timings else None,
                    decode_seconds=timings['predicted_ms']/1000 if timings else None,
                    prefill_tps=timings.get('prompt_per_second'),decode_tps=timings.get('predicted_per_second'),
                    wall_seconds=tr.get('wall_seconds'),ttft_seconds=tr.get('ttft_seconds'),
                    first_generated_event_seconds=tr.get('first_generated_event_seconds'),first_reasoning_seconds=tr.get('first_reasoning_seconds'),
                    first_visible_seconds=tr.get('first_visible_seconds'),first_tool_call_seconds=tr.get('first_tool_call_seconds'),
                    inter_token_latency=tr.get('inter_token_latency'),finish_reason=tr.get('finish_reason'),error=tr.get('error'),
                    ttft_unavailable_reason=tr.get('ttft_unavailable_reason'),
                    inter_token_latency_unavailable_reason=tr.get('inter_token_latency_unavailable_reason'),
                    categorized_tokens_unavailable_reason=tr.get('categorized_tokens_unavailable_reason'),
                    evidence=str(t.relative_to(study))))
                if timings and usage:
                    if timings['prompt_n']+timings['cache_n']!=usage['prompt_tokens']:
                        raise ValueError('Native prefill/cache/input counters do not reconcile: '+str(t))
                    if timings['predicted_n']!=usage['completion_tokens']:raise ValueError('Output counters disagree')
                    if not np.isclose(timings['predicted_per_second'],(timings['predicted_n']-1)*1000/timings['predicted_ms'],rtol=.001,atol=.02):
                        raise ValueError('Decode denominator mismatch')
            row['prefill_seconds']=sum(x['prompt_ms'] for x in native)/1000 if native else None
            row['decode_seconds']=sum(x['predicted_ms'] for x in native)/1000 if native else None
            row['max_context_input_tokens']=max(context_lengths) if context_lengths else None
            row['mean_context_input_tokens']=statistics.mean(context_lengths) if context_lengths else None
            row['post_tool_prefill_calls']=len(post_tool_native)
            row['post_tool_processed_tokens']=sum(x['prompt_n'] for x in post_tool_native) if native else None
            row['post_tool_cached_tokens']=sum(x['cache_n'] for x in post_tool_native) if native else None
            row['last_finish_reason']=last_finish
            row['natural_final_completion']=last_finish=='stop' and row.get('returncode')==0 and not row.get('gateway_errors')
            row['fully_completed_success']=bool(row.get('success')) and row['natural_final_completion']
            if unknown_model_wall:
                row['known_model_seconds_lower_bound']=row.get('model_seconds')
                row.update(model_seconds=None,non_model_seconds=None,orchestration_seconds=None,
                           model_wall_unavailable_reason='At least one forwarded call has no complete native API wall measurement.')
            completions={}
            hook_path=p.parent/'tool-boundaries.jsonl'
            if hook_path.exists():
                for line in hook_path.read_text().splitlines():
                    h=json.loads(line)
                    if h['event'] in ['PostToolUse','PostToolUseFailure']:
                        data=h['data'];key=data.get('tool_use_id') or data.get('tool_call_id') or data.get('tool_name');completions[key]=data
            failed_commands=0
            for span in r.get('tool_spans',[]):
                data=completions.get(span['id'],{});response=data.get('tool_response') or {}
                result_text=response.get('llmContent') if isinstance(response,dict) else str(response)
                exit_match=re.search(r'^Exit Code: (-?\d+)\s*$',result_text or '',re.M)
                code=int(exit_match[1]) if exit_match else None
                failed_commands+=code is not None and code!=0
                tools.append(dict(task=w['task'],case=b['case'],block=b['block'],session_index=i,**span,
                    api_tool_call_id=data.get('tool_call_id'),arguments=data.get('tool_input'),command_exit_code=code,
                    stdout_stderr_combined=result_text,
                    separate_stdout_stderr=None,separate_streams_reason='Unmodified CLI shell tool returns combined stdout/stderr; no invented split.'))
            row['failed_tool_commands']=failed_commands
            row['failed_tool_operations']=sum(bool(x.get('failed')) for x in r.get('tool_spans',[]))
            row['unexecuted_requested_tool_calls']=max(0,(r.get('tool_calls') or 0)-row['executed_tool_calls'])
            sessions.append(row)
    return controlled,sessions,turns,tools,missing


def summarize(controlled,sessions):
    c_summary=[];task_summary=[];paired=[];correlations=[]
    for n in [4096,8192,16384]:
        for o in [128,512,1024,2048]:
            pair={}
            for case in LABELS:
                rows=[r for r in controlled if r['case']==case and r['input_tokens']==n and r['output_tokens']==o]
                qualified=[r for r in rows if r['status']=='qualified']
                metrics={key:describe([r.get(key) for r in qualified]) for key in ['wall_seconds','prefill_tps','decode_tps','prefill_seconds','decode_seconds','gpu_energy_joules']}
                row=dict(case=case,input_tokens=n,output_tokens=o,retained=len(rows),qualified=len(qualified),failed=len(rows)-len(qualified),runtime_blocks=len({r['block'] for r in rows}),metrics=metrics)
                c_summary.append(row);pair[case]=metrics['wall_seconds']['median']
            if all(pair.get(c) is not None for c in LABELS):
                paired.append(dict(kind='controlled',input_tokens=n,output_tokens=o,A_seconds=pair['single-v100'],B_seconds=pair['layer'],
                    delta_seconds=pair['layer']-pair['single-v100'],B_over_A=pair['layer']/pair['single-v100'],
                    relative_latency_change_pct=100*(pair['layer']/pair['single-v100']-1)))
    tasks=sorted({r['task'] for r in sessions})
    for task in tasks:
        pair={}
        for case in LABELS:
            rows=[r for r in sessions if r['task']==task and r['case']==case]
            good=[r for r in rows if r.get('success')]
            metrics={key:describe([r.get(key) for r in rows]) for key in ['wall_seconds','model_seconds','tool_execution_seconds','tool_execution_elapsed_seconds',
                'orchestration_seconds','prefill_seconds','decode_seconds','input_tokens','generated_tokens','processed_prefill_tokens','cached_tokens',
                'model_turns','tool_calls','max_context_input_tokens','mean_context_input_tokens','post_tool_processed_tokens',
                'post_tool_prefill_calls','gpu_energy_joules','quality_score','functional_pass_rate']}
            row=dict(task=task,case=case,terminal=len(rows),successful=len(good),success_rate=len(good)/len(rows) if rows else None,runtime_blocks=len({r['block'] for r in rows}),
                timeout=sum(bool(r.get('timed_out')) for r in rows),infrastructure_failures=sum(r['status']=='infrastructure_failure' for r in rows),
                length_limited_sessions=sum(bool(r.get('length_limited_turns')) for r in rows),
                without_natural_final=sum(not r.get('natural_final_completion',False) for r in rows),
                fully_completed_success=sum(bool(r.get('fully_completed_success')) for r in rows),
                metrics=metrics,successful_latency=describe([r.get('wall_seconds') for r in good]),
                successful_energy=describe([r.get('gpu_energy_joules') for r in good]))
            task_summary.append(row);pair[case]=row
        a,b=pair['single-v100'],pair['layer'];am=a['metrics']['wall_seconds']['median'];bm=b['metrics']['wall_seconds']['median']
        if am is not None and bm is not None:
            paired.append(dict(kind='agent',task=task,A_seconds=am,B_seconds=bm,B_over_A=bm/am,
                relative_latency_change_pct=100*(bm/am-1),A_success_rate=a['success_rate'],B_success_rate=b['success_rate'],
                success_rate_difference_pp=100*(b['success_rate']-a['success_rate']),
                A_successful_median=a['successful_latency']['median'],B_successful_median=b['successful_latency']['median']))
    for case in LABELS:
        medians=[x for x in task_summary if x['case']==case]
        for key in ['tool_calls','max_context_input_tokens','input_tokens','processed_prefill_tokens','post_tool_processed_tokens','generated_tokens','cached_tokens']:
            pairs=[(m['metrics']['wall_seconds']['median'],m['metrics'][key]['median']) for m in medians]
            pairs=[(a,b) for a,b in pairs if a is not None and b is not None]
            if len(pairs)>=3 and len({b for a,b in pairs})>1 and len({a for a,b in pairs})>1:
                result=spearmanr([a for a,b in pairs],[b for a,b in pairs])
                correlations.append(dict(case=case,unit='task median',n=len(pairs),x=key,y='time to termination',spearman_rho=float(result.statistic),
                    interpretation='Exploratory association across authored tasks; not causal; no token/turn pseudoreplication.'))
            else:correlations.append(dict(case=case,unit='task median',n=len(pairs),x=key,y='time to termination',spearman_rho=None,
                unavailable_reason='Too few complete tasks or a constant variable.'))
    agent_pairs=[p for p in paired if p['kind']=='agent'];aggregate=None
    if agent_pairs:
        logs=np.log([p['B_over_A'] for p in agent_pairs]);rng=np.random.default_rng(20261125)
        samples=np.exp(np.mean(rng.choice(logs,(10000,len(logs)),replace=True),axis=1))
        aggregate=dict(unit='paired task medians of all-run time to termination',tasks=len(logs),
            geometric_mean_B_over_A=float(np.exp(np.mean(logs))),paired_task_bootstrap95=[quantile(samples,.025),quantile(samples,.975)],
            limitation='Authored convenience corpus, not random task sampling; interpret latency with success rates and censored/incomplete trials.')
    crossings=[]
    for n in [4096,8192,16384]:
        cells=sorted([p for p in paired if p['kind']=='controlled' and p['input_tokens']==n],key=lambda x:x['output_tokens'])
        brackets=[]
        for a,b in zip(cells,cells[1:]):
            if a['delta_seconds']*b['delta_seconds']<=0 and a['delta_seconds']!=b['delta_seconds']:
                estimate=a['output_tokens']+(b['output_tokens']-a['output_tokens'])*(-a['delta_seconds'])/(b['delta_seconds']-a['delta_seconds'])
                brackets.append(dict(output_bracket=[a['output_tokens'],b['output_tokens']],linear_interpolation=estimate,
                    interpretation='Observed sign-change bracket; interpolation is a derived estimate, not a measured exact crossover.'))
        crossings.append(dict(input_tokens=n,brackets=brackets,status='sign_change_observed' if brackets else 'no_sign_change_in_measured_grid',
                              complete_cells=len(cells)))
    return dict(controlled=c_summary,tasks=task_summary,paired=paired,correlations=correlations,aggregate=aggregate,crossover=crossings)


def figures(out,summary,controlled,sessions,turns,tools,bw):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    output=out/'figures';output.mkdir(exist_ok=True)
    def save(fig,name):
        if not summary['coverage']['complete']:
            caption='Operator early stop: agent cohort incomplete and unbalanced; descriptive only.'
            if name in ['throughput','crossover-heatmap']:caption='240 controlled trials; A1 (60 trials) lacks final live maps. See strict sensitivity.'
            if name=='shared-upstream-bandwidth':caption='150 separate validated transfer trials; host staging has two bus legs per logical byte.'
            fig.text(.5,.005,caption,ha='center',va='bottom',fontsize=8)
            fig.tight_layout(rect=(0,.055,1,1))
        else:fig.tight_layout()
        fig.savefig(output/(name+'.png'),bbox_inches='tight',dpi=300);fig.savefig(output/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    if controlled:
        fig,axes=plt.subplots(1,2,figsize=(10,3.7))
        for case in LABELS:
            for i,n in enumerate([4096,8192,16384]):
                rows=[r for r in controlled if r['case']==case and r['input_tokens']==n and r['status']=='qualified']
                values=[r['prefill_tps'] for r in rows]
                if values:axes[0].scatter([n]*len(values),values,s=9,alpha=.25,color=COLORS[case]);axes[0].plot(n,statistics.median(values),'o',color=COLORS[case],label=LABELS[case] if i==0 else None)
            for n,style in zip([4096,8192,16384],['-','--',':']):
                xx=[];yy=[]
                for o in [128,512,1024,2048]:
                    values=[r['decode_tps'] for r in controlled if r['case']==case and r['input_tokens']==n and r['output_tokens']==o and r['status']=='qualified']
                    if values:xx.append(o);yy.append(statistics.median(values))
                if xx:axes[1].plot(xx,yy,style,marker='o',color=COLORS[case],label=f'{LABELS[case]} / {n//1024}K input')
        axes[0].set(xlabel='Actual input tokens',ylabel='Prefill tokens/s',title='Prefill throughput; 32768 allocated context');axes[0].legend(fontsize=8)
        axes[1].set(xlabel='Actual generated tokens',ylabel='Native decode tokens/s',title='Decode throughput (M-1 timed steps)');axes[1].legend(fontsize=6)
        save(fig,'throughput')
        pairs=[p for p in summary['paired'] if p['kind']=='controlled']
        matrix=np.full((3,4),np.nan)
        for i,n in enumerate([4096,8192,16384]):
            for j,o in enumerate([128,512,1024,2048]):
                p=next((p for p in pairs if p['input_tokens']==n and p['output_tokens']==o),None)
                if p:matrix[i,j]=p['relative_latency_change_pct']
        fig,ax=plt.subplots(figsize=(6.7,3.7));limit=max(1,float(np.nanmax(np.abs(matrix))))
        im=ax.imshow(matrix,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
        ax.set(xticks=range(4),xticklabels=[128,512,1024,2048],yticks=range(3),yticklabels=[4096,8192,16384],xlabel='Generated tokens',ylabel='Input tokens',title='B versus A median latency change (%)')
        for (i,j),v in np.ndenumerate(matrix):
            if np.isfinite(v):ax.text(j,i,f'{v:+.1f}%',ha='center',va='center',color='white' if abs(v)>.6*limit else 'black')
        fig.colorbar(im,ax=ax,label='Negative: B faster; positive: B slower');save(fig,'crossover-heatmap')
    if sessions:
        tasks=sorted({r['task'] for r in sessions});x=np.arange(len(tasks));width=.36
        fig,ax=plt.subplots(figsize=(6.7,3.8))
        for case in LABELS:
            values=sorted(r['wall_seconds'] for r in sessions if r['case']==case and r.get('wall_seconds') is not None)
            if values:ax.step(values,np.arange(1,len(values)+1)/len(values),where='post',color=COLORS[case],label=LABELS[case])
        ax.set(xlabel='End-to-end seconds to termination',ylabel='Empirical cumulative fraction',ylim=(0,1.02),title='All terminal agent sessions; failures retained');ax.legend();save(fig,'agent-end-to-end-distribution')
        fig,ax=plt.subplots(figsize=(11,4.7))
        for offset,case in [(-width/2,'single-v100'),(width/2,'layer')]:
            vals=[]
            for task in tasks:
                rows=[r.get('wall_seconds') for r in sessions if r['task']==task and r['case']==case and r.get('wall_seconds') is not None]
                vals.append(statistics.median(rows) if rows else np.nan)
                ax.scatter([x[tasks.index(task)]+offset]*len(rows),rows,color=COLORS[case],s=11,alpha=.5,zorder=3)
            ax.bar(x+offset,vals,width,color=COLORS[case],alpha=.45,label=LABELS[case])
        ax.set(xticks=x,xticklabels=tasks,ylabel='Seconds to termination',title='Agent sessions: per-task median and every terminal run');ax.tick_params(axis='x',labelrotation=35);ax.legend();save(fig,'agent-task-completion')
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for case in LABELS:
            pts=[r for r in sessions if r['case']==case and r.get('wall_seconds') is not None]
            for successful,marker in [(True,'o'),(False,'x')]:
                rows=[r for r in pts if bool(r.get('success'))==successful]
                axes[0].scatter([r['wall_seconds'] for r in rows],[r.get('quality_score',0) for r in rows],marker=marker,s=22,color=COLORS[case],alpha=.6,label=f'{LABELS[case]} / {"success" if successful else "unsuccessful"}')
            summaries=[t for t in summary['tasks'] if t['case']==case and t['terminal'] and t['metrics']['wall_seconds']['median'] is not None]
            axes[1].scatter([t['metrics']['wall_seconds']['median'] for t in summaries],[100*t['success_rate'] for t in summaries],color=COLORS[case],label=LABELS[case])
        axes[0].set(xlabel='Seconds to termination',ylabel='Independent score (0–100)',title='Success and unsuccessful outcomes remain visible');axes[0].legend(fontsize=6)
        axes[1].set(xlabel='Per-task median seconds',ylabel='Task success rate (%)',ylim=(-4,104),title='Success rate versus task latency');axes[1].legend(fontsize=7);save(fig,'success-versus-latency')
        # Additive breakdown uses per-session native phases and elapsed tool time;
        # means preserve addition, unlike independent medians of components.
        fig,ax=plt.subplots(figsize=(7,4));bottom=np.zeros(2)
        components=[('prefill_seconds','Prefill','#467599'),('decode_seconds','Decode','#b88255'),('tool_execution_elapsed_seconds','Tools elapsed','#5d865f'),('orchestration_seconds','Orchestration','#9a8aaa')]
        complete_rows={case:[r for r in sessions if r['case']==case and all(r.get(k) is not None for k,_,_ in components)
                            and r.get('model_seconds') is not None] for case in LABELS}
        for key,label,color in components:
            vals=[statistics.mean(r[key] for r in complete_rows[case]) if complete_rows[case] else 0 for case in LABELS]
            ax.bar(list(LABELS.values()),vals,bottom=bottom,label=label,color=color);bottom+=vals
        residual=[]
        for case in LABELS:
            rows=complete_rows[case]
            residual.append(statistics.mean(r['model_seconds']-r['prefill_seconds']-r['decode_seconds'] for r in rows) if rows else 0)
        ax.bar(list(LABELS.values()),residual,bottom=bottom,label='API/stream residual',color='#b5b5b5')
        ax.set(ylabel='Mean seconds per session with complete timing',title='Elapsed decomposition; complete-timing n='+str([len(complete_rows[c]) for c in LABELS]));ax.legend(fontsize=7);save(fig,'agent-time-breakdown')
        fig,axes=plt.subplots(1,2,figsize=(9,3.8))
        for i,case in enumerate(LABELS):
            rows=[r for r in sessions if r['case']==case]
            successful_energy=[]
            for success,marker in [(True,'o'),(False,'x')]:
                energy=[r['gpu_energy_joules']/1000 for r in rows if r.get('gpu_energy_joules') is not None and bool(r.get('success'))==success]
                axes[1].scatter([i]*len(energy),energy,s=14,marker=marker,alpha=.4,color=COLORS[case])
                if success:successful_energy=energy
            if successful_energy:axes[1].plot(i,statistics.median(successful_energy),'D',color=COLORS[case])
            for gpu,marker in [(0,'o'),(1,'s')]:
                values=[r.get(f'gpu{gpu}_vram_mib_max') for r in rows];values=[v/1024 for v in values if v is not None]
                axes[0].scatter([i+(gpu-.5)*.15]*len(values),values,s=13,marker=marker,alpha=.4,color=COLORS[case],label=f'{LABELS[case]} / {"V100" if gpu==0 else "RTX"}')
        for ax in axes:ax.set_xticks([0,1],list(LABELS.values()))
        axes[0].set(ylabel='Peak allocated VRAM (GiB)',title='Device memory per task');axes[0].legend(fontsize=6)
        axes[1].set(ylabel='Both boards: energy to termination (kJ)',title='o success, x failure; diamond = successful median');save(fig,'vram-and-energy')
    if tools:
        names=sorted({r['name'] for r in tools});fig,axes=plt.subplots(1,2,figsize=(11,4.2));ax=axes[0]
        for case in LABELS:
            x=[];y=[]
            for i,name in enumerate(names):
                vals=[r['native_seconds'] for r in tools if r['case']==case and r['name']==name and r.get('native_seconds') is not None]
                if vals:x.append(i+(-.08 if case=='single-v100' else .08));y.append(1000*statistics.median(vals))
            ax.scatter(x,y,label=LABELS[case],color=COLORS[case])
        ax.set(xticks=range(len(names)),xticklabels=names,ylabel='Median native tool duration (ms)',title='Tool execution; descriptive calls');ax.tick_params(axis='x',labelrotation=35);ax.legend(fontsize=7)
        for i,case in enumerate(LABELS):
            for j,(key,label,marker) in enumerate([('first_tool_call_seconds','First tool-call event','o'),('wall_seconds','Complete tool-call response','s')]):
                values=[]
                for task in sorted({t['task'] for t in turns}):
                    group=[t[key] for t in turns if t['case']==case and t['task']==task and t.get('finish_reason')=='tool_calls' and t.get(key) is not None]
                    if group:values.append(statistics.median(group))
                axes[1].scatter([i+(j-.5)*.15]*len(values),values,color=COLORS[case],marker=marker,s=16,alpha=.55,label=label if i==0 else None)
        axes[1].set(xticks=[0,1],xticklabels=list(LABELS.values()),ylabel='Per-task median seconds',title='Inference that prepares tool calls');axes[1].legend(fontsize=6);save(fig,'tool-latency')
    if bw:
        modes=sorted({r['mode'] for r in bw});fig,axes=plt.subplots(1,2,figsize=(11,4))
        for mode in modes:
            xx=[];yy=[];low=[];high=[]
            for size in [16,64,256]:
                vals=[r['gb_per_second'] for r in bw if r['mode']==mode and r['buffer_mib']==size]
                if vals:xx.append(size);yy.append(statistics.median(vals));low.append(min(vals));high.append(max(vals))
            axes[0].plot(xx,yy,marker='o',label=mode);axes[0].fill_between(xx,low,high,alpha=.12)
        for gpu,style in [(0,'-'),(1,'--')]:
            for mode in ['h2d_both','d2h_both','host_staged_opposite']:
                vals=[r[f'gpu{gpu}_gb_per_second'] for r in bw if r['mode']==mode and r['buffer_mib']==256]
                if vals:axes[1].plot(f'{mode}\nGPU {gpu}',statistics.median(vals),'o',label=None)
        axes[0].set(xlabel='Buffer size (MiB)',ylabel='Aggregate logical GB/s',title='Shared upstream contention: median and min/max');axes[0].legend(fontsize=6)
        axes[1].set(ylabel='Individual logical GB/s',title='256 MiB workers (staged uses two bus legs)');axes[1].tick_params(axis='x',labelrotation=35,labelsize=6);save(fig,'shared-upstream-bandwidth')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--partial',action='store_true');parser.add_argument('--no-figures',action='store_true');args=parser.parse_args()
    if args.output.resolve().is_relative_to(args.study.resolve()):
        parser.error('Choose an output directory outside the raw study.')
    active=read(args.study/'active-manifest.json')['filename'] if (args.study/'active-manifest.json').exists() else 'immutable-manifest.json'
    manifest=read(args.study/active)
    controlled,sessions,turns,tools,missing=collect(args.study,manifest)
    bw=read(args.study/'bandwidth/measurements.json') if (args.study/'bandwidth/measurements.json').exists() else []
    coverage=dict(controlled_terminal=len(controlled),controlled_qualified=sum(r['status']=='qualified' for r in controlled),
        agent_terminal=len(sessions),agent_successful=sum(bool(r.get('success')) for r in sessions),
        model_turns=sum(t['inference_forwarded'] for t in turns),model_request_attempts=len(turns),tool_calls=len(tools),bandwidth_samples=len(bw),missing=missing,
        complete=len(controlled)==240 and len(sessions)==144 and len(bw)==150)
    if not coverage['complete'] and not args.partial:raise ValueError('Series incomplete; use --partial only for explicitly labelled progress exports: '+str(coverage))
    coverage['controlled_runtime_evidence_gap']=sum(r.get('runtime_qualification')==GAP for r in controlled)
    coverage['controlled_runtime_fully_qualified']=sum(r.get('runtime_qualification')=='qualified' for r in controlled)
    if coverage['complete'] and any(r.get('runtime_qualification') not in ['qualified',GAP] for r in controlled+sessions if r.get('wall_seconds') is not None):
        raise ValueError('Runtime placement/libraries/isolation qualification missing or failed for a measured interval')
    args.output.mkdir(parents=True,exist_ok=True)
    for name,rows in [('controlled',controlled),('sessions',sessions),('model-turns',turns),('tool-calls',tools),('bandwidth',bw)]:
        table(args.output/(name+'.csv'),rows);dump(args.output/(name+'.json'),rows)
    summary=summarize(controlled,sessions);summary['coverage']=coverage
    closure=args.study/'closure/operator-closure.json'
    if closure.exists():
        summary['operator_closure']=read(closure)
        interrupted=summary['operator_closure']['interrupted_session']
        table(args.output/'interrupted-sessions.csv',[interrupted]);dump(args.output/'interrupted-sessions.json',[interrupted])
        interrupted_turns=[]
        for p in sorted((args.study/interrupted['evidence']).glob('model-*/turn.json')):
            t=read(p);native=t.get('timings') or {};usage=t.get('usage') or {}
            interrupted_turns.append(dict(cohort='operator_interrupted_unscored',task=interrupted['task'],case=interrupted['case'],
                index=t['index'],status=t['status'],inference_forwarded='inference_started_unix' in t,
                actual_input_tokens=usage.get('prompt_tokens'),processed_prefill_tokens=native.get('prompt_n'),
                cached_tokens=native.get('cache_n'),generated_tokens=usage.get('completion_tokens'),
                wall_seconds=t.get('wall_seconds'),prefill_seconds=native.get('prompt_ms')/1000 if native else None,
                decode_seconds=native.get('predicted_ms')/1000 if native else None,
                finish_reason=t.get('finish_reason'),error=t.get('error'),evidence=str(p.relative_to(args.study)),
                missing_counters_reason=None if native and usage else 'Operator interrupted an active request; complete native counters unavailable.'))
        table(args.output/'interrupted-model-turns.csv',interrupted_turns);dump(args.output/'interrupted-model-turns.json',interrupted_turns)
        summary['all_inference_turns_including_interrupted']=coverage['model_turns']+sum(t['inference_forwarded'] for t in interrupted_turns)
        with (args.output/'model-turns.jsonl').open('w') as f:
            for t in [*[dict(cohort='terminal_session',**t) for t in turns],*interrupted_turns]:f.write(json.dumps(t,ensure_ascii=False,allow_nan=False)+'\n')
    if not coverage['complete']:
        summary['aggregate_partial_descriptive']=summary['aggregate'];summary['aggregate']=None
        summary['aggregate_unavailable_reason']='Agent ABBA matrix incomplete; no study-wide paired-task comparison from the truncated cohort.'
    strict=[r for r in controlled if r.get('runtime_qualification')=='qualified']
    sensitivity=summarize(strict,[])
    summary['runtime_evidence_sensitivity']=dict(
        policy='Keep only fully qualified runtime windows. See per-cell counts and block coverage for the resulting balance.',
        excluded=len(controlled)-len(strict),controlled=sensitivity['controlled'],paired=sensitivity['paired'],crossover=sensitivity['crossover'])
    dump(args.output/'runtime-evidence-sensitivity.json',summary['runtime_evidence_sensitivity'])
    table(args.output/'runtime-evidence-sensitivity.csv',sensitivity['paired'])
    summary['gpu_timeseries_rows']=export_gpu_timeseries(args.study,args.output,controlled,sessions,manifest['config']['gpu_uuids'])
    summary['bandwidth']=[]
    for mode,size in sorted({(r['mode'],r['buffer_mib']) for r in bw}):
        rows=[r for r in bw if r['mode']==mode and r['buffer_mib']==size]
        summary['bandwidth'].append(dict(mode=mode,buffer_mib=size,
            metrics={key:describe([r.get(key) for r in rows]) for key in ['gb_per_second','gpu0_gb_per_second','gpu1_gb_per_second','elapsed_seconds',
                'gpu0_start_offset_seconds','gpu1_start_offset_seconds']}))
    statistics_rows=[]
    for kind,groups in [('controlled',summary['controlled']),('task',summary['tasks']),('bandwidth',summary['bandwidth'])]:
        for group in groups:
            for metric,stats in group['metrics'].items():
                statistics_rows.append(dict(kind=kind,**{k:group[k] for k in ['task','case','input_tokens','output_tokens','mode','buffer_mib','runtime_blocks'] if k in group},metric=metric,**stats))
            if kind=='task':
                for key,metric in [('successful_latency','successful_wall_seconds'),('successful_energy','successful_gpu_energy_joules')]:
                    statistics_rows.append(dict(kind=kind,task=group['task'],case=group['case'],metric=metric,**group[key]))
    table(args.output/'statistics.csv',statistics_rows)
    summary['analysis_versions']=dict(python=sys.version,numpy=np.__version__,matplotlib=matplotlib.__version__)
    summary['manifest_sha256']=hashlib.sha256((args.study/active).read_bytes()).hexdigest()
    dump(args.output/'summary.json',summary)
    if (controlled or sessions or bw) and not args.no_figures:figures(args.output,summary,controlled,sessions,turns,tools,bw)
    print(json.dumps(coverage,ensure_ascii=False))

if __name__=='__main__':main()
