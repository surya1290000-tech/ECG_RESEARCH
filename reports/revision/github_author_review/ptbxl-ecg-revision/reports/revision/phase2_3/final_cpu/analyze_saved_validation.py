"""Final CPU-only saved-array analysis after training was irrevocably closed.

No model, torch, waveform, cache-X, network, training, or test-set access.
Reuses accepted CPU statistics; emits descriptive selection-biased Fold9 results.
"""
from pathlib import Path
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score

ROOT = Path(__file__).resolve().parents[4]
REV = ROOT / 'reports/revision'
P23 = REV / 'phase2_3'
OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(REV/'core_evaluation'), str(P23)]
import analysis as accepted
from fast_bootstrap import scores
from join_fold9_metadata import load_fold9_metadata

SEEDS = [42, 123, 2024, 3407, 7777]
CLASSES = ['NORM', 'STTC', 'CD', 'MI', 'HYP']
GROUPS = ['GAP_control', 'GMP', 'Attention_control', 'fixed_mV']
REPS = 2000
BOOT_SEED = 20241214
END = datetime(2026, 12, 8, 13, 21, 17, tzinfo=timezone.utc)


def require(value, message):
    if not value:
        raise ValueError(message)


def deadline():
    require(datetime.now(timezone.utc) < END, 'CPU work-window boundary reached')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(x) for x in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(name, obj):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(clean(obj), indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)
    path.with_suffix(path.suffix+'.sha256').write_text(sha(path)+'  '+path.name+'\n')


def write_csv(name, rows):
    rows = clean(rows)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/name).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def payload(path, expected):
    require(sha(path) == expected, 'Prediction hash mismatch: '+str(path))
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k].copy() for k in ('ecg_ids', 'targets', 'probs', 'thresholds')}
    accepted.aligned(a)
    return a


def summarize(rows, group_keys, metrics):
    out = []
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in group_keys), []).append(row)
    for key, group in groups.items():
        require({x['seed'] for x in group} == set(SEEDS), 'Five-seed summary inventory')
        for metric in metrics:
            values = np.array([r[metric] for r in group], dtype=float)
            finite = values[np.isfinite(values)]
            out.append(dict(zip(group_keys, key), metric=metric, seeds=5,
                            defined_seeds=len(finite), mean=float(finite.mean()) if len(finite) else None,
                            sd=float(finite.std(ddof=1)) if len(finite)>1 else None,
                            median=float(np.median(finite)) if len(finite) else None,
                            minimum=float(finite.min()) if len(finite) else None,
                            maximum=float(finite.max()) if len(finite) else None))
    return out


def main():
    started = time.perf_counter()
    deadline()
    authorization = json.loads((REV/'TRAINING_AUTHORIZATION_CLOSURE.json').read_text())
    require(authorization['training_authorized'] is False and authorization['final_inventory']['runs'] == 30,
            'Final training closure required')
    audit_path = P23/'stage_one_closure/STAGE_ONE_CLOSURE_AUDIT.json'
    require(sha(audit_path) == '785b3225175266b8bebf7ea984601529e962207b16a5bb58a6f13024f281daf8',
            'Accepted stage-one audit changed')
    audit = json.loads(audit_path.read_text())
    anchors_path = P23/'FOLD9_SOURCE_ANCHORS.json'
    anchors = json.loads(anchors_path.read_text())
    frozen_path = REV/'core_evaluation/FROZEN_CORE_EVALUATION.json'
    frozen_hash = '38f554da136cb9c19d57cea2a93ca1152e17a8984f236db2238ffbbcbbe13c6a'
    require(sha(frozen_path) == frozen_hash, 'Frozen core evaluator manifest changed')
    cohort = {}
    source_rows = []
    inventory = []
    reference = None
    for i, seed in enumerate(SEEDS):
        deadline()
        stage_pair = P23/f'stage_one_closure/evidence/pairs/{i:02d}'
        manifest = json.loads((stage_pair/'CHECKSUMS.json').read_text())
        for group, rid in [('GMP', f'p23_p1_gmp_s{seed}'), ('fixed_mV', f'p23_n2_fixed_mv_s{seed}')]:
            run = stage_pair/'runs'/rid
            marker_path = run/'COMPLETED.json'
            require(sha(marker_path) == manifest[f'runs/{rid}/COMPLETED.json'], 'Completion marker changed')
            marker = json.loads(marker_path.read_text())
            matched = next(r for r in audit['runs'] if r['run_id'] == rid)
            require(sha(marker_path) == matched['completed_sha256'], 'Accepted retained marker binding')
            pred_path = run/'best_val_probs.npz'
            expected = manifest[f'runs/{rid}/best_val_probs.npz']
            require(expected == marker['best_val_probs_sha256'], 'Prediction manifest disagreement')
            a = payload(pred_path, expected)
            if reference is None:
                reference = a
            accepted.aligned(a, reference)
            require(np.array_equal(a['thresholds'], np.array([marker['val_thresholds_dt01'][c] for c in CLASSES], dtype=a['thresholds'].dtype)), 'Frozen threshold binding')
            cohort.setdefault(group, {})[seed] = a
            ckpt = run/'best_model.pth'
            require(sha(ckpt) == marker['best_ckpt_sha256'] == manifest[f'runs/{rid}/best_model.pth'], 'Selected checkpoint binding')
            history = run/'training_history.csv'
            require(sha(history) == marker['history_csv_sha256'] == manifest[f'runs/{rid}/training_history.csv'], 'History binding')
            source_rows.append(dict(group=group, seed=seed, run_id=rid, prediction=str(pred_path.relative_to(ROOT)),
                                    prediction_sha256=expected, marker_sha256=sha(marker_path),
                                    source_bundle_sha256=audit['pairs'][i]['sha256']))
            inventory.append(dict(id=rid+'__selected', condition=group, seed=seed, model=marker['model'],
                normalization=marker['norm_mode'], loss=marker['loss_mode'], selected_epoch=marker['best_epoch'],
                epochs_trained=20, checkpoint=str(ckpt.relative_to(ROOT)), checkpoint_sha256=marker['best_ckpt_sha256'],
                completion_marker=str(marker_path.relative_to(ROOT)), marker_sha256=sha(marker_path),
                fold9_predictions=str(pred_path.relative_to(ROOT)), fold9_predictions_sha256=expected,
                history=str(history.relative_to(ROOT)), history_sha256=marker['history_csv_sha256'],
                frozen_thresholds=a['thresholds'].tolist(), source_bundle_sha256=audit['pairs'][i]['sha256'],
                config={k: marker[k] for k in ('batch_size','lr','weight_decay','scheduler','loss_mode','norm_mode')},
                clinical_evaluation_authorized=False))
        for group, rid in [('GAP_control', f'core_gap_s{seed}'), ('Attention_control', f'core_attn_s{seed}')]:
            rel = f'pairs/{i:02d}/runs/{rid}/best_val_probs.npz'
            path = REV/'phase2_2/closure/evidence'/rel
            a = payload(path, anchors['files'][rel])
            accepted.aligned(a, reference)
            cohort.setdefault(group, {})[seed] = a
            source_rows.append(dict(group=group, seed=seed, run_id=rid, prediction=str(path.relative_to(ROOT)),
                                    prediction_sha256=anchors['files'][rel], core_plan_sha256=anchors['plan_sha256']))
    require(set(cohort)==set(GROUPS) and all(set(v)==set(SEEDS) for v in cohort.values()), 'Exact condition/seed inventory')
    require(len(inventory)==10 and len({x['id'] for x in inventory})==10, 'Derived checkpoint inventory')
    ids, y, _, _ = accepted.aligned(reference)
    for k in ('ecg_ids','targets'):
        require(hashlib.sha256(reference[k].tobytes()).hexdigest()==anchors['reference_array_hashes'][k], 'Authenticated cohort array binding')
    meta_path = ROOT/'data/ptbxl/ptbxl_database.csv'
    require(sha(meta_path)=='7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b', 'Metadata anchor')
    metadata = load_fold9_metadata(meta_path, ids)
    patients = np.array([metadata[int(i)]['patient_id'] for i in ids])
    require(len(ids)==2146 and len(np.unique(patients))==1917, 'Accepted Fold9 cohort')
    write_csv('CONSUMED_PREDICTION_BINDINGS.csv', source_rows)
    print('Authenticated20savedpredictionarrays;2146Fold9records/1917patients;10derivedcheckpoints', flush=True)

    run_metrics, classes, hyp_rows, calibration_rows, calibration_bins, thresholds = [], [], [], [], [], []
    _, inv, counts = accepted.patient_weights(patients, REPS, BOOT_SEED)
    hyp_draws = {group: [] for group in GROUPS}
    macro_draws = {group: [] for group in GROUPS}
    for group in GROUPS:
        for seed in SEEDS:
            deadline()
            a = cohort[group][seed]; p=a['probs']; t=a['thresholds']
            observed = accepted.metric_vector(y,p,t)
            # Independent sklearn implementation cross-check, including each run's own frozen thresholds.
            check = [np.mean([roc_auc_score(y[:,c],p[:,c]) for c in range(5)]),
                     np.mean([average_precision_score(y[:,c],p[:,c]) for c in range(5)]),
                     f1_score(y,p>=t,average='macro',zero_division=0)]
            require(np.allclose(observed,check,atol=1e-12), 'Vectorized/sklearn metric regression')
            run_metrics.append(dict(group=group, seed=seed, macro_auroc=observed[0], macro_ap=observed[1], macro_f1=observed[2], partition='selection-biased Fold9 validation'))
            cal=accepted.calibration(y,p,10)
            for c,name in enumerate(CLASSES):
                pred=p[:,c]>=t[c]; target=y[:,c].astype(bool)
                tp=int(np.sum(pred&target));fp=int(np.sum(pred&~target));fn=int(np.sum(~pred&target));tn=int(np.sum(~pred&~target))
                div=lambda a,b: a/b if b else float('nan')
                row=dict(group=group,seed=seed,diagnostic_class=name,threshold=t[c],auroc=roc_auc_score(y[:,c],p[:,c]),ap=average_precision_score(y[:,c],p[:,c]),f1=div(2*tp,2*tp+fp+fn),sensitivity=div(tp,tp+fn),specificity=div(tn,tn+fp),precision=div(tp,tp+fp),tp=tp,fp=fp,tn=tn,fn=fn,records=len(y),patients=len(np.unique(patients)))
                classes.append(row)
                thresholds.append(dict(group=group,seed=seed,diagnostic_class=name,threshold=t[c],source='authenticated selected Fold9 predictions; unchanged'))
                calibration_rows.append(dict(group=group,seed=seed,diagnostic_class=name,brier=cal[c]['brier'],ece=cal[c]['ece'],bins=10))
                for b in cal[c]['bins']:
                    calibration_bins.append(dict(group=group,seed=seed,diagnostic_class=name,**b))
            md=[];hd=[]
            for start in range(0,REPS,64):
                w=counts[start:start+64,inv].astype(float)
                md.append(scores(y,p,w,t))
                h=scores(y[:,4:5],p[:,4:5],w,t[4:5])
                ratios=accepted.binary_draws(y[:,4],p[:,4],t[4],w)
                hd.append(np.column_stack((ratios,h[:,1],h[:,2])))
            macro_draws[group].append(np.concatenate(md))
            hdraw=np.concatenate(hd);hyp_draws[group].append(hdraw)
            hrow=classes[-1]
            for j,metric in enumerate(('sensitivity','specificity','precision','ap','f1')):
                ci=accepted.interval(hdraw[:,j],hrow[metric])
                hyp_rows.append(dict(group=group,seed=seed,subgroup='all_Fold9',metric=metric,positive_records=int(y[:,4].sum()),negative_records=int((1-y[:,4]).sum()),**accepted.eligible(y[:,4],patients),**ci))
            isolated=(y[:,4]==1)&(y[:,:4].sum(1)==0)
            sub=accepted.subgroup_ci(y[isolated,4],p[isolated,4],t[4],patients[isolated],REPS,BOOT_SEED)
            for metric in ('sensitivity','specificity','precision'):
                hyp_rows.append(dict(group=group,seed=seed,subgroup='isolated_HYP',metric=metric,
                    positive_records=int(isolated.sum()),negative_records=0,
                    patients=sub['patients'],positive_patients=sub['positive_patients'],negative_patients=sub['negative_patients'],eligible=False,
                    **sub['metrics'][metric],limitation='No negative records: specificity undefined; precision conditions on a positive-only subgroup; AP/AUROC not interpreted'))
            print('Finished saved-array statistics',group,seed,flush=True)
    write_csv('FOLD9_RUN_METRICS.csv',run_metrics)
    write_csv('FOLD9_CLASS_METRICS.csv',classes)
    write_csv('FOLD9_FIVE_SEED_SUMMARY.csv',summarize(run_metrics,['group'],['macro_auroc','macro_ap','macro_f1']))
    write_csv('FOLD9_HYP_PER_SEED_CLUSTERED_CI.csv',hyp_rows)
    write_csv('FOLD9_HYP_FIVE_SEED_SUMMARY.csv',summarize([r for r in classes if r['diagnostic_class']=='HYP'],['group'],['auroc','ap','f1','sensitivity','specificity','precision']))
    write_csv('FOLD9_CALIBRATION.csv',calibration_rows)
    write_csv('FOLD9_CALIBRATION_FIVE_SEED_SUMMARY.csv',summarize(calibration_rows,['group','diagnostic_class'],['brier','ece']))
    write_csv('FOLD9_RELIABILITY_BINS.csv',calibration_bins)
    write_csv('FROZEN_ABLATION_AND_CONTROL_THRESHOLDS.csv',thresholds)

    aggregate,paired,absolute,hyp_aggregate=[],[],[],[]
    for group in GROUPS:
        values=np.array([[r[m] for m in ('macro_auroc','macro_ap','macro_f1')] for r in run_metrics if r['group']==group])
        draws=np.mean(macro_draws[group],axis=0)
        for j,metric in enumerate(('macro_auroc','macro_ap','macro_f1')):
            absolute.append(dict(group=group,metric=metric,seeds=5,**accepted.interval(draws[:,j],values[:,j].mean())))
        hvalues=np.array([[r[m] for m in ('sensitivity','specificity','precision','ap','f1')] for r in classes if r['group']==group and r['diagnostic_class']=='HYP'])
        hdraw=np.mean(hyp_draws[group],axis=0)
        for j,metric in enumerate(('sensitivity','specificity','precision','ap','f1')):
            hyp_aggregate.append(dict(group=group,metric=metric,seeds=5,positive_records=int(y[:,4].sum()),negative_records=int((1-y[:,4]).sum()),**accepted.interval(hdraw[:,j],hvalues[:,j].mean())))
    for variant,control in [('GMP','GAP_control'),('fixed_mV','Attention_control')]:
        v=np.array([[r[m] for m in ('macro_auroc','macro_ap','macro_f1')] for r in run_metrics if r['group']==variant])
        c=np.array([[r[m] for m in ('macro_auroc','macro_ap','macro_f1')] for r in run_metrics if r['group']==control])
        d=v-c
        draws=np.mean(macro_draws[variant],axis=0)-np.mean(macro_draws[control],axis=0)
        for j,metric in enumerate(('macro_auroc','macro_ap','macro_f1')):
            test=accepted.sign_flip(d[:,j])
            aggregate.append(dict(variant=variant,control=control,metric=metric,sign='variant_minus_control',seed_sd=test['sd'],exact_sign_flip_p=test['p'],patterns=32,**accepted.interval(draws[:,j],d[:,j].mean()),inference_status='descriptive validation; no superiority claim; frozen confirmatory families unchanged'))
            for i,seed in enumerate(SEEDS):
                delta=macro_draws[variant][i][:,j]-macro_draws[control][i][:,j]
                paired.append(dict(variant=variant,control=control,seed=seed,metric=metric,**accepted.interval(delta,d[i,j])))
    write_csv('FOLD9_FIVE_SEED_CLUSTERED_CI.csv',absolute)
    write_csv('FOLD9_PAIRED_DIFFERENCES.csv',paired)
    write_csv('FOLD9_PAIRED_FIVE_SEED_CLUSTERED_CI.csv',aggregate)
    write_csv('FOLD9_HYP_FIVE_SEED_CLUSTERED_CI.csv',hyp_aggregate)
    # New derived inventory only; the accepted core inventory is not edited or activated.
    inventory_path=OUT/'DERIVED_ABLATION_EVALUATION_INVENTORY.json'
    write_json(inventory_path.name,dict(schema='derived_completed_ablation_inventory_v1',
        parent_core_evaluator_manifest_sha256=frozen_hash,stage_one_audit_sha256=sha(audit_path),
        child_plan_sha256=audit['plan_sha256'],amendment_sha256=audit['amendment_sha256'],
        checkpoints=inventory,count=10,class_order=CLASSES,canonical_seeds=SEEDS,
        fold9_reference_array_hashes=anchors['reference_array_hashes'],
        source_provenance=audit['external_authentication_provenance'],
        frozen_core_evaluator_unchanged=True,all_execution_approval_flags=False,
        runtime_compatible=False,
        blocker='Requires separately approved normalization-aware derived evaluator support for fixed_mv and model support for GMP; inventory is not inference authorization',
        thresholds='Existing authenticated Fold9 per-class F1 thresholds; no new fitting',
        test_driven_selection_forbidden=True,training_final_inventory=dict(runs=30,epochs=600,optimizer_steps=640800)))
    require(sha(frozen_path)==frozen_hash,'Frozen core inventory post-analysis')
    write_json('CPU_ANALYSIS_PROVENANCE.json',dict(status='PASS',script_sha256=sha(__file__),
        elapsed_seconds=time.perf_counter()-started,completed_utc=datetime.now(timezone.utc).isoformat(),
        source_audit_sha256=sha(audit_path),core_array_anchors_sha256=sha(anchors_path),
        predictions=20,ablation_checkpoints_bound=10,records=2146,patients=1917,
        class_order=CLASSES,bootstrap_replicates=REPS,bootstrap_seed=BOOT_SEED,
        resampling_sha256=hashlib.sha256(counts.tobytes()).hexdigest(),
        seed_aggregation='mean of five per-seed metrics, never ensemble probabilities; paired common patient draws',
        uncertainty='Patient intervals conditional on the five trained seeds and selection-biased Fold9; SD/sign-flip describe across-seed differences; no test claims',
        validation_checks=['20consumedpredictionSHA256','10completionmarkers/checkpoints/historyhashes','exact5seeds/condition','ID/target/referencealignment','frozenownthresholds','Fold9patientjoin','sklearncrosscheck20runs','frozencoreinventoryunchanged'],
        waveform_reads=0,model_inference=False,training=False,fold10=False,gpu=False))
    print(json.dumps(clean(dict(summary=summarize(run_metrics,['group'],['macro_auroc','macro_ap','macro_f1']),paired=aggregate,elapsed_seconds=time.perf_counter()-started)),indent=2),flush=True)


if __name__=='__main__':
    main()
