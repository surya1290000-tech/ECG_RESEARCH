"""Immutable prospective core evaluation choices. No data access on import."""
SEEDS=[42,123,2024,3407,7777]
MODELS=['ecg_resnet_gap','ecg_resnet_attention','xresnet1d','inceptiontime1d']
CLASSES=['NORM','STTC','CD','MI','HYP']
AUTHORIZATION=dict(training=False,inference=False,fold10=False,external=False,profiling=False)
COVERAGE={
 'CORE_METRICS.csv':['R1-01','R1-02','R1-03','R1-05','R2-01','R2-02','R2-07','R3-M01'],
 'PAIRED_STATISTICS.json':['R1-01','R1-07','R1-13','R2-01','R2-05','R3-M03'],
 'HYP_RESULTS.json':['R1-11','R2-11'],
 'CALIBRATION.json':['R3-M12'], 'RELIABILITY.png':['R3-M12'],
 'SUBGROUP_RESULTS.json':['R3-M13'],
 'ATTENTION.npz':['R1-09','R3-M08'], 'ATTENTION_OVERLAY.png':['R1-09','R3-M08'],
 'ROBUSTNESS.json':['R1-10','R2-12','R3-M07','R3-M11'],
 'PROFILE.json':['R1-06','R2-03','R3-M14','R3-m03'],
 'EXTERNAL_FEASIBILITY.json':['R3-M04'],
 'CHECKPOINT_INVENTORY.json':['R1-12','R1-13','R2-06','R2-14','R3-m02','R3-m05']}

def perturbations():
    out=[dict(id=f'lead_{i}',kind='raw_mask',leads=[i]) for i in range(12)]
    for count in (2,4):
        for draw in range(3):out.append(dict(id=f'missing_{count}_{draw}',kind='raw_random_mask',count=count,draw=draw))
    for amplitude in (.1,.2):
        for draw in range(3):out.append(dict(id=f'wander_{amplitude}_{draw}',kind='wander',amplitude_mv=amplitude,hz=.2,draw=draw))
    for snr in (20,10):
        for draw in range(3):out.append(dict(id=f'noise_{snr}_{draw}',kind='noise',snr_db=snr,draw=draw))
    assert len(out)==30
    return out

def definition():
    return dict(schema='bounded_core_evaluation_v1',seeds=SEEDS,models=MODELS,classes=CLASSES,
      jobs=dict(selected=20,exact_epoch5_gap_attention=10,clean_cohort_passes=30,stress_cohort_passes=600),
      checkpoint_selection='Fold9 best AUROC within accepted20; exact epoch5 distinct; no test selection',
      thresholds=dict(objective='Fold9 per-class F1',grid=[.05,.95,.01],prediction='>=',tie_update='strict >',missing='block; no inference or fitting fallback'),
      hyp=dict(target_specificities=[.9,.95],selection='reuse authenticated Fold9 operating table; maximize sensitivity, largest threshold tie-break; grid .001..1',isolated='HYP positive, other four classes negative'),
      bootstrap=dict(replicates=2000,seed=20241214,unit='patient',valid_fraction=.95,seed_aggregation='mean of five per-seed metrics/differences; never average probabilities'),
      families=dict(primary=dict(contrasts=['attention-gap','attention-xresnet','attention-inception'],metrics=['macro_auroc'],p_adjust='Holm',patient_intervals=[.95,1-.05/3]),
        secondary=dict(contrasts=['attention-gap','attention-xresnet','attention-inception'],metrics=['macro_ap','macro_f1'],p_adjust='Holm'),
        epoch5=dict(contrasts=['attention-gap'],metrics=['macro_auroc','macro_ap','macro_f1'],p_adjust='Holm'),
        other='descriptive nominal intervals; no equivalence or subgroup superiority claims'),
      sign_flip=dict(patterns=32,two_sided=True,minimum_p=.0625,assumption='symmetric paired differences'),
      subgroups=dict(min_patients=50,min_positive_patients=20,min_negative_patients=20,age_bands=['<45','45-64','65-79','>=80','suppressed','unknown'],diagnostic_combinations='all32 prespecified exact five-bit combinations; no post-result group selection',sparse='counts/point estimates; no discrimination CI or ranking'),
      calibration=dict(bins=10,edges='fixed equal width [0,1]',correction='none'),
      signals=dict(fs=100,samples=1000,leads=12,unit='physical mV',normalization='frozen per-record per-lead zscore',domain='perturb raw before frozen bandpass/normalization',randomness='SHA256(20241214,ecg_id,condition), shared models/seeds',perturbations=perturbations(),post_mask='implemented distinct domain; not an additional planned cohort'),
      attention=dict(positions=125,representatives='two Fold9 records per class by SHA256(20241214:ecg_id), distinct patients where possible, all5 seeds',alignment='architecture-derived feature centers; overlapping receptive fields; not causal windows',clinical='clinician blinded initial waveform annotations; no clinical-validity claim without review'),
      profile=dict(batch_sizes=[1,16,32,64,128],warmup=50,timed_batches=200,process_repetitions=3,threads=2,precision='float32',input='synthetic',timing='synchronized forward only; sequential models, rotated order',flops='2*Conv/Linear MACs lower bound plus profiler operator coverage; unsupported ops explicit'),
      safety=dict(readiness_c=65,stable_samples=5,interval_seconds=30,timeout_seconds=180,stop_c=82,min_disk_gib=10),
      environment='dedicated non-Kaggle evaluation; no training entrypoint; read-only checkpoints and approved test data',
      authorization=dict(AUTHORIZATION),coverage=COVERAGE)
