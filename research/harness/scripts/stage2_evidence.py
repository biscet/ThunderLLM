"""Offline verification of the explicit R2 runtime-evidence exception."""
import json
from bench import sha,placement_proof

GAP='evidence_gap_final_live_maps_missing'

def read(p):return json.loads(p.read_text())

def declared_gaps(study,manifest):
    amendment=manifest.get('amendment')
    if not amendment:return {}
    parent=study/amendment['parent_manifest']
    if sha(parent)!=amendment['parent_sha256']:raise ValueError('Amendment parent identity mismatch')
    p=study/amendment['recovery_path']
    if sha(p)!=amendment['recovery_sha256']:raise ValueError('Pinned recovery identity mismatch')
    recovery=read(p);runtime=p.parent
    if recovery['status']!=GAP or recovery['inherited_trials']!=amendment['inherited_trials']:
        raise ValueError('Unexpected recovered evidence classification')
    if len(recovery['inherited_trials'])!=60:raise ValueError('R2 inherited cohort differs')
    if sha(runtime/'runtime-qualification.json')!=recovery['original_qualification_sha256']:
        raise ValueError('Original failed qualification changed')
    if (runtime/'runtime/maps-after.txt').exists():raise ValueError('Missing maps must not be fabricated')
    if read(runtime/'runtime/libraries-before.json')!=recovery['current_library_files']:
        raise ValueError('After-exit file comparison does not match original mapped files')
    log=runtime/'runtime/server.log'
    if sha(log)!=recovery['raw_log_sha256']:raise ValueError('Original raw runtime log changed')
    proof=placement_proof(log.read_bytes().decode('utf-8',errors='replace'),[0])
    # JSON serialization converts offloaded-layer tuples to lists.
    if json.loads(json.dumps(proof))!=recovery['final_loader_placement']:
        raise ValueError('Recovered loader placement is not reproducible')
    for row in recovery['inherited_trials']:
        result=study/row['path']
        if sha(result)!=row['sha256'] or sha(result.parent/'raw.json')!=row['raw_sha256']:
            raise ValueError('Inherited trial identity changed')
    return {str(runtime):dict(status=GAP,evidence=str(p.relative_to(study)),
            limitation=recovery['limitation'],inherited_trials=60)}
