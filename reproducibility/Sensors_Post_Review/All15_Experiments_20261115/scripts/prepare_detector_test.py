"""Freeze a metadata-only leaf-detector benchmark before detector inference."""
from shared import *
from collections import Counter, defaultdict
import sqlite3, sys, math

CAT = POST/'All15_Data_Preparation_20261115/dataset'
DB = POST/'Reviewer1_Comments1_3_DataAudit_20261112/dataset_inventory.sqlite'
OUT = ROOT/'04_leaf_detector_test'
sys.path.insert(0,str(CAT.parent))
from archive_dataset import ArchiveDataset

def evenly(items,n):
    if n>=len(items):return items
    return [items[math.floor((j+.5)*len(items)/n)] for j in range(n)]

def sample_group(rows,n):
    cells=defaultdict(list)
    for r in rows:cells[(r['capture_time'][:8],r['view'])].append(r)
    for rr in cells.values():rr.sort(key=lambda r:hashlib.sha256(('20261115|'+r['source_id']).encode()).hexdigest())
    keys=sorted(cells)
    if len(keys)>=n:return [cells[k][0] for k in evenly(keys,n)]
    selected=[];depth=0
    while len(selected)<n:
        available=[cells[k][depth] for k in keys if len(cells[k])>depth]
        selected.extend(evenly(available,min(n-len(selected),len(available))));depth+=1
    return selected

def sample_species(rows,n=240):
    groups=defaultdict(list)
    for r in rows:groups[r['setup_group']].append(r)
    quotas={k:0 for k in sorted(groups)}
    while sum(quotas.values())<min(n,len(rows)):
        for k in quotas:
            if quotas[k]<len(groups[k]) and sum(quotas.values())<min(n,len(rows)):quotas[k]+=1
    return sorted([r for k,q in quotas.items() for r in sample_group(groups[k],q)],key=lambda r:r['source_id'])

def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'manifest.jsonl').exists():raise RuntimeError('Manifest already frozen; do not replace it.')
    c=sqlite3.connect('file:'+str(DB)+'?mode=ro',uri=True)
    ts=list(c.execute("select distinct stem,m.bytes,crc,pot_group from members m join archives using(archive_id) where kind='TS' and extension='.jpg'"))
    ids={r[0] for r in ts};fingerprints={(r[1],r[2]) for r in ts};groups={r[3] for r in ts}
    mapping=json.loads((CAT.parent/'archive_mapping.json').read_text())
    kinds={int(r['local_archive_id']):Path(r['official_path']).name.split('_')[0] for r in mapping};kinds[1]='SbL'
    flow={};selected=[]
    for f in sorted(CAT.glob('*/sources.jsonl')):
        code=f.parent.name[:2];eligible=[];other=[];counts=Counter()
        for r in read_rows(f):
            counts['all_paired_sources']+=1
            if r['quality_flags']:counts['quality_flagged']+=1;continue
            outside=(r['source_id'] not in ids and (r['image_bytes'],r['image_zip_crc']) not in fingerprints)
            r['original_detector_independence']='outside_entire_TS_source_pool' if outside else 'historical_split_membership_unknown'
            r['image_archive_kind']=kinds[r['image_archive_id']]
            r['setup_group_present_in_TS']=r['setup_group'] in groups
            (eligible if outside else other).append(r)
        counts['outside_TS_candidates']=len(eligible);counts['inside_TS_candidates']=len(other)
        chosen=sample_species(eligible if eligible else other)
        counts['selected']=len(chosen);flow[code]={'counts':dict(counts),'plant_name':chosen[0]['plant_name'],
            'independence':chosen[0]['original_detector_independence'],'selected_groups':dict(Counter(r['setup_group'] for r in chosen)),
            'selected_archive_kinds':dict(Counter(r['image_archive_kind'] for r in chosen)),
            'group_presence_in_TS':{r['setup_group']:r['setup_group_present_in_TS'] for r in chosen}}
        selected.extend(chosen)
    # Read only the small JSON metadata here; no detector or image outcome is used for selection.
    with ArchiveDataset(CAT) as ds:
        for r in selected:
            raw=ds._archive(r['label_archive_id']).read(r['label_member']);d=json.loads(raw)
            boxes=[];titles=[];bad=[]
            for j,a in enumerate(d.get('annotations',[])):
                poly=a.get('plant_polygon',[])
                if len(poly)<6 or len(poly)%2:bad.append(j);continue
                xs=[float(x) for x in poly[::2]];ys=[float(y) for y in poly[1::2]]
                b=[min(xs),min(ys),max(xs),max(ys)]
                if not all(math.isfinite(v) for v in b) or b[2]<=b[0] or b[3]<=b[1]:bad.append(j);continue
                boxes.append(b);titles.append(a.get('plant_polygonTitle',''))
            r.update(label_sha256=hashlib.sha256(raw).hexdigest(),ground_truth_polygon_boxes=boxes,
                     annotation_titles=titles,invalid_annotation_indices=bad,
                     metadata_image_name=d.get('picInfo',{}).get('ImageName'),
                     metadata_class_id=d.get('info',{}).get('ClassID'))
            if r['metadata_class_id']!=r['setup_group']:raise ValueError('Class ID mismatch: '+r['source_id'])
    p=OUT/'manifest.jsonl'
    with p.open('w') as f:
        for r in selected:f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
    audit=json.loads((OLD_E2E/'evidence/runtime_asset_audit.json').read_text())
    models={r['name']:r for r in audit['detectors'] if r['name']!='whole_plant'}
    for spec in flow.values():
        m=models[spec['plant_name']];path=OLD_E2E/'repository'/m['path'];assert sha(path)==m['sha256']
        spec['model']={'path':str(path),'sha256':m['sha256'],'imgsz':int(m['stored_overrides']['imgsz'])}
    protocol={'frozen_utc':stamp(),'manifest_sha256':sha(p),'species':flow,'selected_images':len(selected),
        'selection':'Up to 240 images per species; equal setup-group quotas with redistribution; evenly spaced date/view cells; SHA256 source-ID order inside cells. Fixed before detector inference; no performance-based selection.',
        'TS_source_ID_count':len(ids),'TS_source_catalogue_sha256':hashlib.sha256(json.dumps(sorted(ts),ensure_ascii=False).encode()).hexdigest(),
        'independence_evidence':'Author confirmed all 15 original detectors used TS/TL only. Candidate source ID and (JPEG byte size, ZIP CRC32) must both be absent from the entire TS catalogue to be treated as independent. Re-encoded duplicate images and physical replacement-pot identity are not established by this audit.',
        'unverified_species':['03','13','15'],
        'unverified_handling':'Retain a separate descriptive benchmark for these species; never pool them into the verified-independent aggregate.',
        'annotation_scope':'Axis-aligned boxes from the same annotated plant_polygon entries used in original preprocessing. Usually two designated leaves per photo; not an exhaustive annotation of every visible leaf.',
        'preprocessing':'Decode original JPEG with OpenCV; convert polygon bounds to YOLO xywh rounded to six decimals as in the original script; square letterbox, RGB, /255. Full original JPEGs streamed from ZIP; no output-based filtering.',
        'inference':{'split':'test','batch':1,'conf':0.001,'iou':0.5,'max_det':300,'augment':False,'half':False,'rect':False,'device':'cpu','imgsz':'Per original checkpoint: Boston fern 960; remaining 14 species 1280.'},
        'confidence_explanation':'Use 0.001 confidence floor for the full precision-recall/AP curve; the recovered test call used 0.25. Also recompute fixed-confidence precision/recall and AP with scores >=0.25 to reproduce that operating-point restriction. NMS IoU remains 0.5, distinct from matching IoU.',
        'metrics':'Ultralytics DetectionValidator matching and DetMetrics AP at IoU 0.50:0.05:0.95. Report fixed conf=0.25 precision/recall/F1, no-detection frequency, and annotated-box/image counts. No test-tuned threshold, checkpoint or resolution.',
        'author_confirmation_sha256':sha(OUT/'author_confirmation.json'),
        'source_metadata_manifest_hashes':{str(f.relative_to(CAT)):sha(f) for f in sorted(CAT.glob('*/sources.jsonl'))},
        'script_sha256':sha(__file__)}
    write(OUT/'protocol.json',protocol)
    write(OUT/'preparation_status.json',{'state':'prepared','utc':stamp(),'n_images':len(selected),'n_species':len(flow),'verified_independent_species':12,'historical_split_unknown_species':3,'invalid_annotation_count':sum(len(r['invalid_annotation_indices']) for r in selected)})
    print('DETECTOR_MANIFEST_FROZEN',len(selected),'images; 12 independent species, 3 descriptive-only species',flush=True)

if __name__=='__main__':main()
