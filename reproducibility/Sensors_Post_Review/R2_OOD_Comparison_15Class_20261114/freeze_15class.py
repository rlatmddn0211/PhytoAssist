"""Preserve prior data, add score-unseen images, and freeze all 15 classes."""
import json,hashlib,collections
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;POST=HERE.parent;PRIOR=POST/'R2_OOD_Comparison_20261114'
OLD=POST/'PlantCLEF_Evaluation_20261111'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
assert not (HERE/'calibration_manifest.json').exists(),'Do not overwrite frozen membership'
intent=read(HERE/'expansion_intent.json');prior=read(PRIOR/'calibration_manifest.json')
test=read(OLD/'evaluation_manifest.json');candidates=read(HERE/'supplement_review_candidates.json')['records']
audit=read(HERE/'supplement_overlap_audit.json')
assert not audit['exact_matches'] and not audit['perceptual_matches_hamming_le_8'] and not audit['within_supplement_near_pairs']
# Every candidate was viewed on five contact sheets before any new inference.
# For borderline orchid images, original large renditions were also inspected.
# These are framing decisions, not expert botanical re-identifications.
eligible=set('''
C2-T01-005 C2-T01-006 C2-T01-010 C2-T01-012 C2-T01-017 C2-T01-018
C2-T05-001 C2-T05-002 C2-T05-004 C2-T05-006 C2-T05-007 C2-T05-008
I2-T10-001 I2-T10-002 I2-T10-005 I2-T10-007 I2-T10-008 I2-T10-009 I2-T10-010 I2-T10-011 I2-T10-014 I2-T10-015
I2-T15-001 I2-T15-002 I2-T15-003 I2-T15-005 I2-T15-006 I2-T15-007 I2-T15-008 I2-T15-009 I2-T15-010 I2-T15-011 I2-T15-012
I2-T08-002 I2-T08-006 I2-T08-010 I2-T08-013 I2-T08-023 I2-T08-024
'''.split())
byid={r['id']:r for r in candidates};assert eligible<=set(byid)
need=dict(intent['additional_needed']);chosen=[];decisions=[]
for r in candidates:
 ok=r['id'] in eligible
 select=ok and need.get(r['class_key'],0)>0
 if select:chosen.append(r);need[r['class_key']]-=1
 decisions.append({'id':r['id'],'visible_focal_foliage_eligible':ok,'selected':select,
   'reason':'first_eligible_in_fixed_source_order_until_prespecified_minimum' if select else 'eligible_but_minimum_already_met' if ok else 'insufficient_clear_focal_foliage__distant_or_obscured_subject_or_flower_fruit_bark_roots_focus',
   'new_candidate_model_scores_seen':False,'reviewer':'AI assistant; no expert botanical relabeling'})
assert all(n==0 for n in need.values()),need
records=[dict(r,source_dataset='PlantCLEF 2022 trusted metadata (retained prior calibration)') for r in prior['records']]
classes={r['key']:r['index'] for r in test['classes']}
fields=['id','group','class_key','class_ko','class_en','species','genus','family','observation_key','source','original_url',
        'license','attribution','photo_id','taxon_id','quality_grade','observed_on','source_dataset','rendition','sha256','pixel_sha256','phash']
for r in chosen:
 p=HERE/r['local_path'];assert sha(p)==r['sha256']
 records.append({k:r.get(k) for k in fields}|{'image_path':str(p.relative_to(POST.parent)),
    'true_class_index':classes[r['class_key']],
    'screening_note':'Focal foliage screened before new scoring; class follows recorded source metadata. First eligible candidates in fixed order supplement the frozen prior calibration to at least five images per target class.'})
counts=dict(collections.Counter(r['group'] for r in records));perclass=dict(collections.Counter(r['class_key'] for r in records if r['group']=='target'))
assert len(perclass)==15 and min(perclass.values())>=5
assert counts=={'target':104,'nontarget':101} and len(chosen)==20
test_ids={r['observation_key'] for r in test['records']};obs=[r['observation_key'] for r in records]
assert len(set(obs))==len(records) and not set(obs)&test_ids
save(HERE/'supplement_screening_decisions.json',{'reviewed_before_new_scoring':True,'new_candidates':len(candidates),'decisions':decisions})
manifest={'created_at_utc':datetime.now(timezone.utc).isoformat(),'status':'frozen_before_v2_scoring',
 'root_directory':str(POST.parent),'selection':'All prior calibration images retained; add first eligible, fresh observations in fixed source order until every target class has at least five images.',
 'counts':counts,'per_target_class':perclass,'target_classes_absent':[],
 'nontarget_species_count':len({r['species'] for r in records if r['group']=='nontarget'}),
 'prior_manifest_sha256':sha(PRIOR/'calibration_manifest.json'),'prior_records_retained':len(prior['records']),
 'supplement_size':len(chosen),'supplement_source_counts':dict(collections.Counter(r['source_dataset'] for r in chosen)),
 'supplement_overlap_audit_sha256':sha(HERE/'supplement_overlap_audit.json'),
 'limitations':['Small and unbalanced calibration set: five to ten images per target class.',
   'Supplemental target images have two sources: PlantCLEF and current iNaturalist research-grade observations; source shift is possible.',
   'Selection was by an AI assistant without classifier scores for the new images; source taxonomic labels were not independently expert-verified.',
   'Prior 12-class comparative test results were already known; this is an explicitly requested follow-up coverage expansion, not a new blinded benchmark.',
   'Distinct source observations do not establish independent physical plants.',
   'Exact historical 700/446 manifests are unavailable, limiting exhaustive overlap auditing against those original historical collections.'],
 'records':records}
save(HERE/'calibration_manifest.json',manifest)
protocol=read(PRIOR/'frozen_protocol.json')
protocol['version']='2026-11-14 v2: all-15-target-class calibration expansion'
protocol['status']='Frozen before v2 calibration/model scoring; prior v1 test results known'
protocol['frozen_at_utc']=datetime.now(timezone.utc).isoformat()
protocol['prior_version_protocol_sha256']=sha(PRIOR/'frozen_protocol.json')
protocol['expansion_intent_sha256']=sha(HERE/'expansion_intent.json')
protocol['calibration']={'source':'185 prior images plus 20 fresh images (6 PlantCLEF, 14 iNaturalist)',
 'final_size':len(records),'counts':counts,'target_classes':15,'minimum_per_target_class':5,
 'per_target_class':perclass,'missing_target_classes':[],
 'manifest_sha256':sha(HERE/'calibration_manifest.json'),'prior_records_retained':185,
 'screening':'AI assistant, prior to new scoring; source labels, no expert botanical relabeling.',
 'separation':'New observations excluded from entire prior source pool; file, pixel, observation/source and perceptual-hash audits found no overlap. Existing 546 test images remain fixed.'}
protocol['test']['previously_evaluated_with_msp_energy_odin']=True
protocol['test']['claim']='Follow-up paired comparison after all-15-class calibration expansion; not a newly blinded test cohort.'
save(HERE/'frozen_protocol.json',protocol)
save(HERE/'expanded_class_coverage.json',{'target_classes':15,'per_target_class':perclass,'additional_ids':[r['id'] for r in chosen],
 'test_target_classes':15,'test_targets':239,'test_nontargets':307,'test_unchanged':True})
print(json.dumps({'counts':counts,'per_class':perclass,'supplement':[r['id'] for r in chosen],'sources':manifest['supplement_source_counts']},ensure_ascii=False,indent=2))
