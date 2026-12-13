"""Manifest-wide seed/prediction export; failures retained, no replacement images."""
from __future__ import annotations
from pathlib import Path
import json,os,socket,time
import numpy as np
import torch
from .data import read_manifest,load_rgb_tensor_array,valid_array,digest
from .training import gate_report,model_for,prepare_device
from .bank import source_bank
from .checkpoints import load_reviewed,checkpoint_requirements
from .protocol import protocol_metadata, object_digest, cohort_digest
from dermssl.w3_components import DegenerateCase,USLTextPolicy,usl_text_pseudolabel


_TEMPORARY_ABSTENTION_POLICY_ID='rpi_temporary_generation_coverage_bridge_20261019'
_TEMPORARY_ABSTENTION_EXPIRY='scientific_resolution_of_border_polarity_tie'
_TEMPORARY_OVERALL_CAP=0.10
_TEMPORARY_DATASET_CAP=0.15
_PREPARATION_OUTPUT_MARKER='PREPARATION_ONLY.json'


def initialize_preparation_output(out,*,manifest_sha256,source_receipt_sha256,expected_image_ids):
    """Create a marked, non-consumable output root for bounded preparation pilots."""
    out=Path(out)
    if out.exists():raise ValueError('Never overwrite another preparation pilot')
    if any(not isinstance(value,str) or len(value)!=64 for value in
           (manifest_sha256,source_receipt_sha256)):
        raise ValueError('Preparation pilot requires pinned manifest and sample-receipt SHA-256 values')
    ids=list(expected_image_ids)
    if (not ids or len(ids)>64 or len(set(ids))!=len(ids)
            or any(not isinstance(image_id,str) or not image_id for image_id in ids)):
        raise ValueError('Preparation pilot requires 1-64 unique, nonempty image IDs')
    out.mkdir(parents=True)
    marker={'schema_version':1,'purpose':'rpi_generate_export_writer_calibration',
            'preparation_only':True,'method':'rpi_net','stage':'generate',
            'manifest_sha256':manifest_sha256,'source_receipt_sha256':source_receipt_sha256,
            'expected_image_ids':ids,'expected_image_count':len(ids),
            'execution_enabled':False,'controller_input':False,
            'launch_ready':False,'training_started':False,
            'resource_budget_measured':False,
            'controller_invoked':False,'gate_report_invoked':False,
            'training_started':False,'successful_pseudos_manifest_emitted':False,
            'global_resource_budget_measured':False}
    (out/_PREPARATION_OUTPUT_MARKER).write_text(json.dumps(marker,indent=2)+'\n')
    return marker


def _write_pseudo_case(case,rgb,maps,valid,entry,origin):
    """Shared real pseudo-mask/review writer used by export and preparation pilots."""
    maps[:,valid[0]==0]=.5
    from .review import save_review
    save_review(rgb,maps,valid[0],case)
    paths=[];hashes=[]
    for source,value in enumerate(maps):
        path=case/f'pseudo_{source}.npy';np.save(path,value)
        paths.append(str(path.resolve()));hashes.append(digest(path))
    np.save(case/'valid.npy',valid[0]);valid_path=case/'valid.npy'
    entry.update(pseudo_paths=paths,pseudo_sha256s=hashes,
                 pseudo_provenance=[origin.copy() for _ in paths],
                 valid_path=str(valid_path.resolve()),valid_sha256=digest(valid_path))
    return entry


def write_preparation_pseudo_case(out,index,row,rgb,maps,valid,origin,*,audit):
    """Use the production pseudo-map writer without creating a training manifest."""
    out=Path(out);marker_path=out/_PREPARATION_OUTPUT_MARKER
    if not marker_path.is_file():
        raise ValueError('Preparation-only output marker is required')
    marker=json.loads(marker_path.read_text())
    if any((out/name).exists() for name in
           ('manifest.json','successful_pseudos_manifest.json','gate.json')):
        raise ValueError('Preparation-only output cannot contain a consumable manifest or gate')
    ids=marker.get('expected_image_ids',[])
    if (marker.get('preparation_only') is not True
            or marker.get('purpose')!='rpi_generate_export_writer_calibration'
            or not isinstance(index,int) or index<0 or index>=len(ids)
            or row.get('image_id')!=ids[index]
            or marker.get('manifest_sha256')!=origin.get('input_manifest_sha256')):
        raise ValueError('Preparation case does not match its isolated sample binding')
    case=out/f'case_{index:06d}'
    if case.exists():raise ValueError('Never overwrite another preparation case')
    case.mkdir()
    entry={key:row[key] for key in ('image_id','dataset','image_path','image_sha256')}
    _write_pseudo_case(case,rgb,maps,valid,entry,origin)
    record={'index':index,'image_id':row['image_id'],'dataset':row['dataset'],
            'image_sha256':row['image_sha256'],'status':'ok',
            'foreground_fraction':float((maps>=.65).mean()),'audit':audit}
    with (out/'cases.jsonl').open('a') as stream:
        stream.write(json.dumps(record,allow_nan=False)+'\n')
    return entry,record


def usl_saliency_diagnostics(saliency, raw_spatial_logits, policy, selection_audit=None):
    """Return bounded saliency statistics only; never persist either spatial map."""
    values = np.asarray(saliency, dtype=np.float64)
    raw = np.asarray(raw_spatial_logits, dtype=np.float64)
    if (values.ndim != 2 or values.size == 0 or not np.isfinite(values).all()
            or np.any((values < 0) | (values > 1))):
        raise ValueError('Finite 2D normalized USL saliency in [0,1] required')
    if raw.ndim != 2 or raw.size == 0 or not np.isfinite(raw).all():
        raise ValueError('Finite 2D raw spatial logits required for USL diagnostics')
    selected_area = None if selection_audit is None else selection_audit.get('selected_area')
    if selected_area is not None and (type(selected_area) is not int or selected_area < 0 or selected_area > values.size):
        raise ValueError('Selected component area is outside the saliency grid')
    return {
        'raw_spatial_logit_mean': float(raw.mean()),
        'raw_spatial_logit_std': float(raw.std()),
        'saliency_mean': float(values.mean()),
        'saliency_std': float(values.std()),
        'saliency_p05': float(np.quantile(values, 0.05)),
        'saliency_p50': float(np.quantile(values, 0.50)),
        'saliency_p95': float(np.quantile(values, 0.95)),
        'fraction_below_low': float(np.mean(values < policy.low)),
        'fraction_uncertain': float(np.mean((values >= policy.low) & (values <= policy.high))),
        'fraction_above_high': float(np.mean(values > policy.high)),
        'selected_component_area_pixels': selected_area,
        'selected_component_fraction': (None if selected_area is None
                                        else float(selected_area / values.size)),
    }


def _abstention_coverage(rows,abstentions):
    totals={}
    for row in rows:
        dataset=row.get('dataset')
        if not isinstance(dataset,str) or not dataset:
            raise ValueError('Every generation row must declare a dataset for abstention coverage')
        totals[dataset]=totals.get(dataset,0)+1
    failures={name:0 for name in totals}
    for record in abstentions:
        dataset=record.get('dataset')
        if dataset not in failures:
            raise ValueError('Abstention dataset is absent from the input manifest')
        failures[dataset]+=1
    by_dataset={name:{'count':failures[name],'denominator':denominator,
                      'fraction':failures[name]/denominator}
                for name,denominator in sorted(totals.items())}
    return {'overall':{'count':len(abstentions),'denominator':len(rows),
                       'fraction':len(abstentions)/len(rows) if rows else 0.0},
            'by_dataset':by_dataset}


def _abstention_record(*,method,stage,row,error,elapsed_seconds):
    """Build one stable abstention record, preserving only known provenance."""
    audit={}
    for name in ('scale','cause'):
        value=getattr(error,name,None)
        if value is not None:
            audit[name]=value
    stage_detail=getattr(error,'stage_detail',None)
    record={'image_id':row['image_id'],'dataset':row['dataset'],'method':method,
            'source':getattr(error,'source',None),'source_role':getattr(error,'source_role',None),
            'stage':stage,'stage_detail':stage_detail,'status':'abstained','reason':str(error),
            'elapsed_seconds':elapsed_seconds,'audit':audit}
    if 'index' in row:
        record['index']=row['index']
    return record


def _temporary_coverage_acceptance(config,method,stage,coverage):
    policy=config.get('temporary_abstention_policy')
    if policy is None:
        return False,'zero_tolerance'
    if (not isinstance(policy,dict) or policy.get('temporary') is not True
            or policy.get('policy_id')!=_TEMPORARY_ABSTENTION_POLICY_ID
            or policy.get('allowed_stage')!='generate'
            or policy.get('expires_after')!=_TEMPORARY_ABSTENTION_EXPIRY
            or policy.get('max_overall_abstention_fraction')!=_TEMPORARY_OVERALL_CAP
            or policy.get('max_per_dataset_abstention_fraction')!=_TEMPORARY_DATASET_CAP):
        raise ValueError('Temporary abstention policy does not match the reviewed bridge contract')
    if method not in {'rpi_net','usl_net'} or stage!='generate':
        raise ValueError('Temporary abstention bridge is restricted to RPI/USL generate')
    overall=coverage['overall']['fraction']
    dataset_max=max((item['fraction'] for item in coverage['by_dataset'].values()),default=0.0)
    return (overall<=_TEMPORARY_OVERALL_CAP and dataset_max<=_TEMPORARY_DATASET_CAP,
            'temporary_coverage_bridge')


def _validate_temporary_estimate_output(method,stage,out,config):
    estimate=config.get('temporary_resource_estimate') if isinstance(config,dict) else None
    if estimate is None:
        return
    if (method!='rpi_net' or stage!='generate'
            or not isinstance(estimate,dict)
            or estimate.get('policy_id')!='rpi_generate_estimated_resource_bridge_20261019'):
        raise ValueError('Temporary resource estimate is restricted to RPI generate')
    expected=Path(estimate.get('run_root',''))/'01_generate'
    if not expected.is_absolute() or Path(out).resolve()!=expected.resolve():
        raise ValueError('Generate output path differs from the single estimated run_root')


def _controller_process_argv(pid):
    if os.name!='posix':
        raise ValueError('Cannot verify the active UNABIA controller process on this platform')
    try:
        raw=Path(f'/proc/{pid}/cmdline').read_bytes()
    except OSError as error:
        raise ValueError('Cannot read the process command line for the controller lock owner') from error
    return [part.decode(errors='replace') for part in raw.split(b'\0') if part]


def _assert_live_controller_lock(lock,ledger_step,plan_path):
    pid=lock.get('pid')
    if (not isinstance(pid,int) or pid<=0 or lock.get('host')!=socket.gethostname()
            or not isinstance(lock.get('started_utc'),(int,float))):
        raise ValueError('Controller lock identity is malformed or belongs to another host')
    if os.getppid()!=pid:
        raise ValueError('Estimated generate must be a direct child of the locked controller process')
    try:
        os.kill(pid,0)
    except OSError as error:
        raise ValueError('Controller lock PID is stale or not alive') from error
    argv=_controller_process_argv(pid)
    if (not any('run_segmentation_controller_v8.py' in arg for arg in argv)
            or '--execute' not in argv):
        raise ValueError('Lock owner is not the executing segmentation controller')
    try:
        plan_index=argv.index('--plan')
        process_plan=Path(argv[plan_index+1]).resolve()
    except (ValueError,IndexError,OSError) as error:
        raise ValueError('Active controller command does not identify its plan') from error
    if process_plan!=Path(plan_path).resolve():
        raise ValueError('Active controller is running a different plan than the estimate')
    step_started=ledger_step.get('started_utc')
    if (not isinstance(step_started,(int,float))
            or abs(float(lock['started_utc'])-float(step_started))>60.0):
        raise ValueError('Controller lock and generate ledger step are not from the same run start')


def _claim_temporary_estimated_attempt(method,stage,manifest_path,out,config,gate_path,gate,*,resume=False):
    estimate=config.get('temporary_resource_estimate') if isinstance(config,dict) else None
    if estimate is None:
        return
    if method!='rpi_net' or stage!='generate':
        raise ValueError('Temporary resource estimate can claim only RPI generate')
    run_root=Path(estimate['run_root']).resolve()
    if Path(out).resolve()!=run_root/'01_generate' or (Path(out).exists() and not resume):
        raise ValueError('Estimated generate output must be the unused bound 01_generate path')
    ledger_path=run_root/'ledger.json';lock_path=run_root/'controller.lock'
    if not ledger_path.is_file() or not lock_path.is_file():
        raise ValueError('Estimated generate exception requires the active production controller ledger and lock')
    ledger=json.loads(ledger_path.read_text(encoding='utf-8'))
    lock=json.loads(lock_path.read_text(encoding='utf-8'))
    step_id='01_generate'
    step=ledger.get('steps',{}).get(step_id,{})
    identity=step.get('identity',{})
    repo_root=Path(__file__).resolve().parents[4]
    config_path=(repo_root/gate['config_path']).resolve()
    plan_path=(repo_root/estimate['plan_path']).resolve()
    if digest(plan_path)!=estimate['plan_sha256']:
        raise ValueError('One-stage plan changed before the estimated generate attempt')
    plan=json.loads(plan_path.read_text(encoding='utf-8'))
    if len(plan.get('steps',[]))!=1 or plan['steps'][0].get('id')!=step_id:
        raise ValueError('Estimated execution plan must contain only 01_generate')
    expected_identity={
        'plan_sha256':estimate['plan_sha256'],
        'method':'rpi_net',
        'step':plan['steps'][0],
        'manifest_sha256':digest(manifest_path),
        'gate_sha256':digest(gate_path),
        'config_sha256':digest(config_path),
    }
    controller_step=ledger.get('steps',{}).get(step_id,{})
    if (ledger.get('method')!='rpi_net' or ledger.get('plan_sha256')!=estimate['plan_sha256']
            or ledger.get('status')!='running' or controller_step.get('status')!='running'
            or identity!=expected_identity):
        raise ValueError('Controller ledger/lock does not match the one-stage estimated generate plan')
    _assert_live_controller_lock(lock,controller_step,plan_path)
    marker=run_root/'.rpi-generate-estimated-attempt.json'
    claim={'policy_id':estimate['policy_id'],'plan_sha256':estimate['plan_sha256'],
           'manifest_sha256':digest(manifest_path),'gate_sha256':digest(gate_path),
           'config_sha256':digest(config_path),'maximum_attempts':1,
           'resource_budget_measured':False}
    if resume:
        if not marker.is_file():
            raise ValueError('Resuming estimated generate requires existing attempt claim marker')
        existing_claim=json.loads(marker.read_text(encoding='utf-8'))
        if existing_claim!=claim:
            raise ValueError('Existing estimated generate attempt claim does not match current run identity')
        return
    try:
        with marker.open('x',encoding='utf-8') as stream:
            stream.write(json.dumps(claim,indent=2)+'\n')
    except FileExistsError as error:
        raise ValueError('The single estimated generate attempt has already been claimed') from error


def _usl_generator(config):
    from ..usl_net.model import USLSeedGenerator,ContrastiveFusion
    profile=config.get('ccam_variant','legacy_v8')
    if profile in ('ccam_stabilized_v1', 'ccam_direct_v1', 'ccam_principled_v1'):
        if digest(config['source_bank'])!=config.get('source_bank_sha256'):
            raise ValueError('Stabilized USL source bank differs from the configured checkpoint profile')
        if config.get('fusion_rms_epsilon')!=1e-6:
            raise ValueError('Stabilized USL fusion epsilon differs from the checkpoint profile')
        if profile == 'ccam_stabilized_v1':
            if (config.get('fusion_profile',{}).get('kind')!='per_image_block_rms'
                    or config.get('fusion_profile',{}).get('epsilon')!=1e-6
                    or config.get('head_profile',{}).get('kind')!='per_image_spatial_logit_standardization'
                    or config.get('head_profile',{}).get('epsilon')!=1e-6
                    or config.get('head_profile',{}).get('variance_unbiased') is not False):
                raise ValueError('Stabilized USL normalization profile differs from the checkpoint contract')
        elif profile == 'ccam_direct_v1':
            if (config.get('fusion_profile',{}).get('kind')!='per_image_block_rms'
                    or config.get('fusion_profile',{}).get('epsilon')!=1e-6
                    or config.get('head_profile',{}).get('kind')!='raw_spatial_logits'):
                raise ValueError('Direct USL normalization profile differs from the checkpoint contract')
        elif profile == 'ccam_principled_v1':
            if (config.get('fusion_profile',{}).get('kind')!='per_image_block_rms'
                    or config.get('fusion_profile',{}).get('epsilon')!=1e-6
                    or config.get('head_profile',{}).get('kind')!='batchnorm_head'):
                raise ValueError('Principled USL normalization profile differs from the checkpoint contract')
    fusion=ContrastiveFusion(source_bank(config['source_bank'],('simclr','mocov1','mocov2')),
                             profile=profile, rms_epsilon=config.get('fusion_rms_epsilon',1e-6))
    model=USLSeedGenerator(fusion,profile=profile)
    expected_extra=({'adaptation_profile':profile,
                     'source_bank_manifest_sha256':config['source_bank_sha256'],
                     'fusion_rms_epsilon':config['fusion_rms_epsilon']}
                    if profile in ('ccam_stabilized_v1', 'ccam_direct_v1', 'ccam_principled_v1') else None)
    load_reviewed(model.ccam,config['ccam_checkpoint'],config['ccam_provenance'],expected_method='usl_ccam',
                  expected_extra=expected_extra, **checkpoint_requirements(config,'ccam_checkpoint'))
    return model


def _reconstruct_resumed_generate_state(out,manifest_records,sources,origin,stage):
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    cases_path=out/'cases.jsonl'
    raw_lines=[line for line in cases_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    existing_cases=[json.loads(line) for line in raw_lines]
    start_index=len(existing_cases)
    if start_index>len(manifest_records):
        raise ValueError('Existing cases.jsonl exceeds manifest record count')
    ok_indices=[]
    for idx,rec in enumerate(existing_cases):
        row=manifest_records[idx]
        if (rec.get('index')!=idx or rec.get('image_id')!=row['image_id']
                or rec.get('image_sha256')!=row['image_sha256']):
            raise ValueError(f'Existing case record at index {idx} does not match manifest identity')
        if rec.get('status')=='ok':
            ok_indices.append(idx)
    def build_ok_entry(idx):
        row=manifest_records[idx]
        case=out/f'case_{idx:06d}'
        valid_path=case/'valid.npy'
        pseudo_files=[case/f'pseudo_{s}.npy' for s in range(sources)]
        if not case.is_dir() or not valid_path.is_file() or any(not p.is_file() for p in pseudo_files):
            raise ValueError(f'Missing pseudo/valid files for completed case_{idx:06d}')
        paths=[str(p.resolve()) for p in pseudo_files]
        hashes=[digest(p) for p in pseudo_files]
        entry={k:row[k] for k in ('image_id','dataset','image_path','image_sha256')}
        entry.update(pseudo_paths=paths,pseudo_sha256s=hashes,
                     pseudo_provenance=[origin.copy() for _ in paths],
                     valid_path=str(valid_path.resolve()),valid_sha256=digest(valid_path))
        return entry
    with ThreadPoolExecutor(max_workers=16) as pool:
        records=list(pool.map(build_ok_entry,ok_indices))
    failures=0;invalid_image_ids=[];abstentions=[];fallback_records=[]
    for idx,rec in enumerate(existing_cases):
        st=rec.get('status')
        if st=='abstained':
            rec.setdefault('method',origin['method'])
            rec.setdefault('source',None)
            rec.setdefault('source_role',None)
            rec.setdefault('stage',stage)
            rec.setdefault('stage_detail',None)
            rec.setdefault('reason','Abstained; historical reason unavailable')
            rec.setdefault('audit',{})
            failures+=1;abstentions.append(rec)
        elif st=='invalid_image':
            invalid_image_ids.append(manifest_records[idx]['image_id'])
        elif st=='fallback_degenerate':
            fallback_records.append(rec)
        elif st!='ok':
            raise ValueError(f'Unsupported status in existing cases.jsonl: {st}')
    for stale in sorted(out.glob('case_*')):
        if stale.is_dir():
            try:
                stale_idx=int(stale.name.split('_',1)[1])
            except (IndexError,ValueError):
                continue
            if stale_idx>=start_index:
                shutil.rmtree(stale)
    return start_index,records,failures,invalid_image_ids,abstentions,fallback_records


def _sled_row_worker(task):
    row,size,sled_config,hair_removal=task
    from ..sled.pipeline import segment
    t0=time.monotonic()
    rgb,image_valid=load_rgb_tensor_array(row,size,hair_removal=hair_removal)
    if not image_valid:
        return ('invalid_image',rgb,None,None,time.monotonic()-t0)
    valid=valid_array(row,size)
    try:
        res=segment(np.rint(rgb.transpose(1,2,0)*255).astype(np.uint8),valid[0].astype(bool),sled_config)
        return ('ok',rgb,valid,res,time.monotonic()-t0)
    except DegenerateCase as error:
        return ('degenerate',rgb,valid,
                (str(error),getattr(error,'source',None),getattr(error,'source_role',None),
                 getattr(error,'stage_detail',None),getattr(error,'scale',None),
                 getattr(error,'cause',None)),
                time.monotonic()-t0)


def export(method,stage,manifest_path,out,config,gate_path,*,revision,sink=None,resume=False):
    if stage not in {'generate','predict'}:raise ValueError('Seed generation or final prediction stage required')
    if resume and stage!='generate':raise ValueError('Resume is only supported for generate export')
    _validate_temporary_estimate_output(method,stage,out,config)
    gate=gate_report(gate_path,method,manifest_path,training=False,config=config,stage=stage)
    document=read_manifest(manifest_path,purpose=stage)
    out=Path(out)
    if resume:
        if (not out.is_dir() or not (out/'config.json').is_file()
                or not (out/'gate.json').is_file() or not (out/'cases.jsonl').is_file()):
            raise ValueError('Resume requires an existing generate directory with config.json, gate.json, and cases.jsonl')
        if (out/'summary.json').exists() or (out/'successful_pseudos_manifest.json').exists():
            raise ValueError('Cannot resume an already finalized generate directory')
        saved_config=json.loads((out/'config.json').read_text(encoding='utf-8'))
        if object_digest(saved_config)!=object_digest(config) or digest(out/'gate.json')!=digest(gate_path):
            raise ValueError('Resume config or gate does not match the existing generate directory')
    elif out.exists():raise ValueError('Never overwrite another run')
    _claim_temporary_estimated_attempt(method,stage,manifest_path,out,config,gate_path,gate,resume=resume)
    size=config.get('resolution',224);device=prepare_device(config);model=None;checkpoint_receipt=None
    if method=='sled':
        from ..sled.pipeline import SLEDConfig,segment
        sled_config=SLEDConfig(**{k: v for k, v in config.get('sled',{}).items() if k in SLEDConfig.__dataclass_fields__})
    elif stage=='generate' and method=='usl_net':model=_usl_generator(config)
    elif stage=='generate' and method=='rpi_net':
        from ..rpi_net.seeds import RPISeedGenerator
        bank=source_bank(config['source_bank'],('mocov3','mocov2','dino'))
        default_kmeans_backend='torch_cuda' if device.type=='cuda' else 'sklearn_cpu'
        model=RPISeedGenerator(bank['mocov3'],bank['mocov2'],bank['dino'],
                               kmeans_backend=config.get('rpi_kmeans_backend',default_kmeans_backend))
    elif stage=='generate':raise ValueError('TriDermNet consumes reviewed pseudo labels; it is not an independent seed generator')
    else:
        model=model_for(method)
        checkpoint_origin=load_reviewed(model,config['checkpoint'],config['checkpoint_provenance'],expected_method=method,
                                       **checkpoint_requirements(config))
        checkpoint_receipt={'method':method,'checkpoint_sha256':digest(config['checkpoint']),
                            'provenance_sha256':digest(config['checkpoint_provenance']),
                            'lineage':checkpoint_origin.get('lineage'),
                            **protocol_metadata(document)}
    if model is not None:model.to(device).eval()
    origin={'method':method,'producer_revision':revision,'input_manifest_sha256':digest(manifest_path),
            'uses_expert_masks':False,'uses_diagnoses':False}
    sources=4 if method=='rpi_net' and stage=='generate' else 1
    if resume:
        start_index,records,failures,invalid_image_ids,abstentions,fallback_records=_reconstruct_resumed_generate_state(
            out,document['records'],sources,origin,stage)
    else:
        start_index=0;out.mkdir(parents=True);records=[];failures=0;invalid_image_ids=[];abstentions=[];fallback_records=[]
        (out/'config.json').write_text(json.dumps(config,indent=2,allow_nan=False)+'\n')
        (out/'gate.json').write_bytes(Path(gate_path).read_bytes())
        if checkpoint_receipt is not None:
            (out/'checkpoint.lineage.json').write_text(json.dumps(checkpoint_receipt,indent=2,allow_nan=False)+'\n')
    sled_pool=None;sled_stream=None
    if method=='sled' and os.name=='posix' and (len(document['records'])-start_index)>=16:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        workers=max(1,int(os.environ.get('SLED_WORKERS','8')))
        sled_pool=ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'))
        sled_stream=sled_pool.map(
            _sled_row_worker,
            ((row,size,sled_config,config.get('hair_removal',False))
             for row in document['records'][start_index:]),
            chunksize=2,
        )
    try:
        for index,row in enumerate(document['records']):
            if index<start_index:continue
            started=time.monotonic();entry={k:row[k] for k in ('image_id','dataset','image_path','image_sha256')}
            case=out/f'case_{index:06d}';case.mkdir()
            try:
                if sled_stream is not None:
                    sled_status,rgb,valid,sled_payload,worker_elapsed=next(sled_stream)
                    image_valid=(sled_status!='invalid_image')
                else:
                    rgb,image_valid=load_rgb_tensor_array(row,size,hair_removal=config.get('hair_removal',False))
                if not image_valid:
                    invalid_image_ids.append(row['image_id'])
                    record={'index':index,'image_id':row['image_id'],'image_sha256':row['image_sha256'],
                            'image_path':row['image_path'],'status':'invalid_image',
                            'reason':'Frozen image bytes could not be decoded; prediction/pseudo-label generation skipped',
                            'elapsed_seconds':time.monotonic()-started}
                    with (out/'cases.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
                    if sink is not None:sink.log({'processed':index+1,'abstentions':failures,
                                                  'invalid_images':len(invalid_image_ids),
                                                  'case_seconds':record['elapsed_seconds']})
                    continue
                if sled_stream is not None:
                    if sled_status=='degenerate':
                        err_msg,err_src,err_role,err_stage,err_scale,err_cause=sled_payload
                        exc = DegenerateCase(err_msg)
                        exc.source = err_src
                        exc.source_role = err_role
                        exc.stage_detail=err_stage
                        exc.scale=err_scale
                        exc.cause=err_cause
                        raise exc
                    result=sled_payload
                    maps=result['mask'][None].astype(np.float32);audit=result['metadata']
                elif method=='sled':
                    valid=valid_array(row,size)
                    result=segment(np.rint(rgb.transpose(1,2,0)*255).astype(np.uint8),valid[0].astype(bool),sled_config)
                    maps=result['mask'][None].astype(np.float32);audit=result['metadata']
                else:
                    valid=valid_array(row,size)
                    images=torch.from_numpy(rgb)[None].to(device)
                    if stage=='generate' and method=='rpi_net':
                        with torch.enable_grad():maps=model(images,config.get('seed',42))[0]
                        audit={'sources':4,'cam_target':'ssl_feature_energy','cluster_polarity':'border_majority_background'}
                    else:
                        if stage=='generate':
                            policy=USLTextPolicy(**config.get('usl_policy',{}))
                            raw_logits=[]
                            hook=model.ccam.background.register_forward_hook(
                                lambda _module, _inputs, output: raw_logits.append(output.detach()))
                            try:
                                with torch.no_grad():output=model(images)
                            finally:
                                hook.remove()
                            if len(raw_logits)!=1:
                                raise RuntimeError('USL CCAM raw-logit diagnostic hook did not run exactly once')
                            value=output[0,0].cpu().numpy()
                            diagnostics=usl_saliency_diagnostics(
                                value,raw_logits[0][0,0].cpu().numpy(),policy)
                            try:
                                pseudo,audit=usl_text_pseudolabel(value,policy)
                            except DegenerateCase as error:
                                error.saliency_diagnostics=diagnostics
                                raise
                            selected_area=audit['selected_area']
                            diagnostics['selected_component_area_pixels']=selected_area
                            diagnostics['selected_component_fraction']=float(selected_area/value.size)
                            audit['saliency_diagnostics']=diagnostics
                            maps=pseudo[None]
                        else:
                            with torch.no_grad():output=model(images)
                            probability=output['logits'].sigmoid()[0,0].cpu().numpy()
                            np.save(case/'probability.npy',probability)
                            maps=(probability>=.5)[None].astype(np.float32);audit={'threshold':.5,'output':'final_mask_not_confident_pixels_only'}
                is_fallback = bool(
                    method == 'sled' and (
                        audit.get('is_fallback')
                        or audit.get('status') == 'fallback_degenerate'
                        or any('fallback' in str(a) for a in audit.get('scale_audits', []))
                    )
                )
                case_status = 'fallback_degenerate' if is_fallback else 'ok'
                _write_pseudo_case(case,rgb,maps,valid,entry,origin)
                valid_path=Path(entry['valid_path'])
                record={'index':index,'image_id':row['image_id'],'image_sha256':row['image_sha256'],
                        'status':case_status,'elapsed_seconds':time.monotonic()-started,
                        'foreground_fraction':float((maps>=.65).mean()),'audit':audit}
                if stage=='predict':
                    # The final map includes all pixels. Invalid pixels are explicit
                    # abstentions and never silently disappear from the denominator.
                    probability_path=case/'probability.npy'
                    if not probability_path.exists():
                        np.save(probability_path,maps[0])
                    record.update(prediction_path=str(probability_path.resolve()),
                                  prediction_sha256=digest(probability_path),
                                  valid_path=str(valid_path.resolve()),valid_sha256=digest(valid_path))
                entry['status'] = case_status
                if is_fallback:
                    fallback_records.append(entry)
                else:
                    records.append(entry)
            except DegenerateCase as error:
                failures+=1
                record=_abstention_record(method=method,stage=stage,row={**row,'index':index},
                                          error=error,elapsed_seconds=time.monotonic()-started)
                record['image_sha256']=row['image_sha256']
                if hasattr(error,'saliency_diagnostics'):
                    record['audit']['saliency_diagnostics']=error.saliency_diagnostics
                abstentions.append(record)
            # Geometry/hash/runtime failures stop the run; do not hide them as abstention.
            with (out/'cases.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
            if sink is not None:sink.log({'processed':index+1,'abstentions':failures,'case_seconds':record['elapsed_seconds']})
    finally:
        if sled_pool is not None:
            sled_pool.shutdown(wait=True,cancel_futures=True)
    # Keep original denominator in evidence. Refuse to call a partial list the full pool.
    coverage=_abstention_coverage(document['records'],abstentions)
    temporary_policy=False
    policy_kind='zero_tolerance'
    if 'temporary_abstention_policy' in config:
        temporary_policy,policy_kind=_temporary_coverage_acceptance(config,method,stage,coverage)
    if invalid_image_ids:
        status='rejected_invalid_images'
    elif not failures:
        status='complete'
    elif stage=='predict':
        status='completed_with_abstentions'
    elif temporary_policy:
        status='accepted_under_temporary_policy'
    elif policy_kind=='zero_tolerance':
        status='rejected_abstention_zero_tolerance'
    else:
        status='rejected_temporary_abstention_coverage'
    report={'method':method,'stage':stage,'status':status,
            'input_count':len(document['records']),'successful_count':len(records),'abstentions':failures,
            'fallback_degenerate_count':len(fallback_records),
            'fallback_degenerate_ids':[r['image_id'] for r in fallback_records],
            'completion_state':'completed_with_abstentions' if status in ('accepted_under_temporary_policy','completed_with_abstentions')
            else ('completed' if status=='complete' else 'rejected'),
            'invalid_image_count':len(invalid_image_ids),'invalid_image_ids':invalid_image_ids,
            'input_manifest_sha256':digest(manifest_path),'producer_revision':revision,
            'input_cohort_sha256':cohort_digest(document['records']),
            'config_sha256':object_digest(config),'gate_sha256':digest(gate_path),
            'cases_sha256':digest(out/'cases.jsonl'),
            'export_complete':not invalid_image_ids and (failures==0 or stage=='predict'),
            'abstention_coverage':coverage,
            'abstention_policy':{
                'kind':policy_kind,
                'temporary':policy_kind=='temporary_coverage_bridge',
                'accepted_partial_export':status in ('accepted_under_temporary_policy','completed_with_abstentions'),
                'policy_id':_TEMPORARY_ABSTENTION_POLICY_ID if policy_kind=='temporary_coverage_bridge' else None,
                'expires_after':_TEMPORARY_ABSTENTION_EXPIRY if policy_kind=='temporary_coverage_bridge' else None,
                'max_overall_abstention_fraction':_TEMPORARY_OVERALL_CAP if policy_kind=='temporary_coverage_bridge' else 0.0,
                'max_per_dataset_abstention_fraction':_TEMPORARY_DATASET_CAP if policy_kind=='temporary_coverage_bridge' else 0.0,
            },
            'prediction_threshold':.5,'threshold_inclusive':True,
            **protocol_metadata(document)}
    if stage=='predict':
        report['checkpoint_kind']='image_wise_no_checkpoint' if method=='sled' else 'trained'
        if checkpoint_receipt is not None:
            report['checkpoint_lineage_sha256']=digest(out/'checkpoint.lineage.json')
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    if invalid_image_ids:
        raise ValueError('Invalid frozen images blocked complete export; IDs: '+', '.join(invalid_image_ids))
    if stage=='generate' and failures and not temporary_policy:
        if policy_kind=='zero_tolerance':
            raise ValueError('Abstentions retained in cases.jsonl; zero-tolerance generation policy rejected partial pool')
        raise ValueError('Abstentions retained in cases.jsonl; temporary coverage limit exceeded')
    if stage=='generate':
        document['records']=records;document['count']=len(records)
        (out/'successful_pseudos_manifest.json').write_text(json.dumps(document,indent=2)+'\n')
        if fallback_records:
            fb_doc = dict(document, records=fallback_records, count=len(fallback_records))
            (out/'fallback_degenerate_manifest.json').write_text(json.dumps(fb_doc,indent=2)+'\n')
    return report
