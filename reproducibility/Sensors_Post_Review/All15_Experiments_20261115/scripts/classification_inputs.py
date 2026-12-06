from shared import *
from collections import Counter,defaultdict

STAGES={'holdout':'02_environment_holdout','random':'03_image_random_control'}
FOLDS={'holdout':['L_to_B','B_to_L'],'random':['A_to_B','B_to_A']}

def sources_and_crops(kind):
    sources=read_rows(DATA/'manifests/prepared_sources.jsonl')
    crops=read_rows(DATA/'manifests/crops.jsonl')
    if kind=='random':
        assign={r['source_id']:r for r in read_rows(ROOT/STAGES[kind]/'assignments.jsonl')}
        for rows in [sources,crops]:
            for r in rows:
                a=assign[r['source_id']]
                r.update(control_partition=a['control_partition'],control_role=a['control_role'])
    return sources,crops

def select(rows,kind,code,fold,subset):
    first,second=fold.split('_to_')
    if kind=='holdout':
        return [r for r in rows if r['species_code']==code and
                (r['place']==second if subset=='test' else r['place']==first and r['development_role']==subset)]
    return [r for r in rows if r['species_code']==code and
            (r['control_partition']==second if subset=='test' else
             r['control_partition']==first and r['control_role']==('reserve' if subset=='gap' else subset))]

def model_location(kind,code,fold):
    if code in OLD_CODES:
        return (OLD_LOEO if kind=='holdout' else OLD_RANDOM)/'models'/(code+'_'+fold)
    return ROOT/STAGES[kind]/'models'/(code+'_'+fold)

def input_hashes():
    return {str(p.relative_to(DATA)):sha(p) for p in [DATA/'manifests/prepared_sources.jsonl',DATA/'manifests/crops.jsonl',DATA/'protocol.json']}

def assert_frozen(kind):
    lock=json.loads((ROOT/STAGES[kind]/'run_lock.json').read_text())
    assert lock['input_hashes']==input_hashes()
    for n,h in lock['implementation_hashes'].items(): assert sha(ROOT/'scripts'/n)==h,n
    if kind=='random':assert sha(ROOT/STAGES[kind]/'assignments.jsonl')==lock['assignments_sha256']
    return lock
