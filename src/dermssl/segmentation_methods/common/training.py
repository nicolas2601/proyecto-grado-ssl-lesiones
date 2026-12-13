"""Shared controlled training of own adaptations; every run needs gate evidence."""
from __future__ import annotations
import datetime,hashlib,json,math,os,random,time,subprocess
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Sampler
from .data import read_manifest,make_dataset,digest
from .checkpoints import save_checkpoint,load_reviewed,training_lineage,checkpoint_requirements
from .protocol import validate_binding, protocol_metadata

_STOP_REQUESTED=False

_RPI_RESOURCE_ESTIMATE_POLICY_ID='rpi_generate_estimated_resource_bridge_20261019'
_RPI_RESOURCE_ESTIMATE_EXPIRY='first_generate_attempt_and_full_phase_measurement_review'


def request_stop(signum=None,frame=None):
    global _STOP_REQUESTED
    _STOP_REQUESTED=True


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def prepare_device(config):
    device=torch.device(config.get('device','cpu'))
    if device.type=='cpu':return device
    if device.type!='cuda' or not torch.cuda.is_available():raise ValueError('Requested training device unavailable')
    budget=config.get('resources',{}).get('max_gpu_memory_mb')
    if not isinstance(budget,(int,float)) or budget<=0:raise ValueError('CUDA needs an explicitly measured GPU memory budget')
    free,total=torch.cuda.mem_get_info(device)
    reserve=config.get('resources',{}).get('gpu_reserve_mb',1024)
    if budget+reserve>free/(1024**2):raise ValueError('Insufficient free GPU memory for registered budget and reserve')
    torch.cuda.set_per_process_memory_fraction(budget*(1024**2)/total,device)
    return device


def _temporary_resource_estimate_path(reference,repo_root):
    if not isinstance(reference,dict):
        raise ValueError('Temporary estimate artifact reference must be an object')
    relative=reference.get('path');expected=reference.get('sha256')
    if not isinstance(relative,str) or Path(relative).is_absolute():
        raise ValueError('Temporary estimate artifact path must be repository-relative')
    path=(repo_root/relative).resolve()
    if not path.is_relative_to(repo_root):
        raise ValueError('Temporary estimate artifact must remain inside the repository')
    if not isinstance(expected,str) or digest(path)!=expected:
        raise ValueError('Temporary estimate artifact SHA-256 mismatch')
    return path


def _temporary_resource_review_path(reference,repo_root):
    relative=reference.get('path') if isinstance(reference,dict) else None
    if not isinstance(relative,str) or Path(relative).is_absolute():
        raise ValueError('Temporary estimate review receipt path must be repository-relative')
    path=(repo_root/relative).resolve()
    if not path.is_relative_to(repo_root) or not path.is_file():
        raise ValueError('Temporary estimate review receipt is missing or outside the repository')
    return path


def _validate_temporary_resource_estimate(report,method,manifest_path,document,config,*,training,stage,gate_path):
    """Validate the one-run RPI generate estimate exception without changing measured evidence."""
    estimate=config.get('temporary_resource_estimate') if isinstance(config,dict) else None
    accepted=report.get('resource_budget_estimate_accepted')
    if estimate is None:
        if accepted is True:
            raise ValueError('Estimate acceptance predicate requires a bound temporary estimate policy')
        return False
    if (not isinstance(estimate,dict) or estimate.get('temporary') is not True
            or estimate.get('policy_id')!=_RPI_RESOURCE_ESTIMATE_POLICY_ID
            or estimate.get('expires_after')!=_RPI_RESOURCE_ESTIMATE_EXPIRY
            or method!='rpi_net' or stage!='generate' or training is not False
            or config.get('stages')!=['generate'] or config.get('execution_enabled') is not True
            or report.get('resource_budget_estimate_accepted') is not True
            or report.get('resource_budget_measured') is not False
            or report.get('temporary_resource_estimate')!=estimate
            or report.get('input_manifest_sha256')!=digest(manifest_path)
            or estimate.get('manifest_sha256')!=digest(manifest_path)
            or estimate.get('maximum_attempts')!=1):
        raise ValueError('Temporary estimate is restricted to the bound single RPI generate stage')
    expiry=estimate.get('expires_at')
    try:
        expires=datetime.datetime.fromisoformat(expiry.replace('Z','+00:00'))
    except (AttributeError,TypeError,ValueError) as error:
        raise ValueError('Temporary resource estimate expiry must be an ISO-8601 timestamp') from error
    if expires.tzinfo is None or datetime.datetime.now(datetime.timezone.utc)>=expires.astimezone(datetime.timezone.utc):
        raise ValueError('Temporary resource estimate has expired')

    repo_root=Path(__file__).resolve().parents[4]
    evidence_path=_temporary_resource_estimate_path(estimate.get('evidence_receipt'),repo_root)
    evidence=json.loads(evidence_path.read_text(encoding='utf-8'))
    if (evidence.get('status')!='prepared_temporary_estimate_pending_fresh_review'
            or evidence.get('temporary') is not True
            or evidence.get('policy_id')!=_RPI_RESOURCE_ESTIMATE_POLICY_ID
            or evidence.get('method')!='rpi_net' or evidence.get('stage')!='generate'
            or evidence.get('expires_after')!=_RPI_RESOURCE_ESTIMATE_EXPIRY
            or evidence.get('expires_at')!=estimate.get('expires_at')
            or evidence.get('manifest_sha256')!=digest(manifest_path)
            or evidence.get('manifest_path')!=os.fspath(manifest_path)
            or evidence.get('manifest_count')!=document.get('count')
            or evidence.get('plan_path')!=estimate.get('plan_path')
            or evidence.get('plan_sha256')!=estimate.get('plan_sha256')
            or evidence.get('run_root')!=estimate.get('run_root')
            or evidence.get('resource_budget_measured') is not False):
        raise ValueError('Temporary resource estimate receipt is not bound to this generate run')

    estimate_review_path=_temporary_resource_review_path(estimate.get('review_receipt'),repo_root)
    authorization_path=_temporary_resource_review_path(
        {'path':config.get('execution_authorization_receipt')},repo_root)
    authorization=json.loads(authorization_path.read_text(encoding='utf-8'))
    estimate_review=json.loads(estimate_review_path.read_text(encoding='utf-8'))
    plan_path=(repo_root/estimate['plan_path']).resolve()
    config_path=(repo_root/report.get('config_path','')).resolve()
    if any(not path.is_relative_to(repo_root) for path in (plan_path,config_path)):
        raise ValueError('Temporary estimate binding paths must remain inside the repository')
    auth_bindings=authorization.get('artifact_bindings',{})
    auth_review=auth_bindings.get('estimate_review_receipt',{})
    auth_scope=authorization.get('authorized_scope',{})
    review_reference=estimate.get('review_receipt',{})
    expected_review_path=review_reference.get('path')
    if (authorization.get('status')!='explicitly_authorized_single_stage_pending_final_evidence_audit'
            or auth_bindings.get('estimate_receipt',{}).get('sha256')!=digest(evidence_path)
            or auth_bindings.get('config',{}).get('sha256')!=digest(config_path)
            or auth_bindings.get('config',{}).get('canonical_sha256')!=_json_hash(config)
            or auth_bindings.get('plan',{}).get('sha256')!=digest(plan_path)
            or auth_bindings.get('gate',{}).get('sha256')!=digest(gate_path)
            or auth_review.get('path')!=expected_review_path
            or auth_review.get('sha256')!=digest(estimate_review_path)
            or auth_scope.get('method')!='rpi_net'
            or auth_scope.get('stage_id')!='01_generate'
            or auth_scope.get('stage')!='generate'
            or auth_scope.get('maximum_attempts')!=1
            or auth_scope.get('run_root')!=estimate.get('run_root')
            or auth_scope.get('manifest_sha256')!=digest(manifest_path)
            or auth_scope.get('estimate_policy_id')!=estimate.get('policy_id')
            or auth_scope.get('estimate_expires_at')!=estimate.get('expires_at')):
        raise ValueError('Execution authorization receipt does not bind the temporary estimate review receipt')
    if (estimate_review.get('status')!='reviewed_temporary_estimate_not_measurement'
            or estimate_review.get('temporary') is not True
            or estimate_review.get('policy_id')!=_RPI_RESOURCE_ESTIMATE_POLICY_ID
            or estimate_review.get('method')!='rpi_net'
            or estimate_review.get('stage')!='generate'
            or estimate_review.get('estimate_receipt_sha256')!=digest(evidence_path)
            or estimate_review.get('config_sha256')!=digest(config_path)
            or estimate_review.get('config_canonical_sha256')!=_json_hash(config)
            or estimate_review.get('plan_sha256')!=digest(plan_path)
            or estimate_review.get('gate_sha256')!=digest(gate_path)
            or estimate_review.get('manifest_sha256')!=digest(manifest_path)
            or estimate_review.get('run_root')!=estimate.get('run_root')
            or estimate_review.get('expires_at')!=estimate.get('expires_at')
            or estimate_review.get('expires_after')!=estimate.get('expires_after')
            or estimate_review.get('estimate_receipt_status')!=evidence.get('status')
            or estimate_review.get('resource_budget_measured') is not False):
        raise ValueError('Temporary estimate review receipt is missing or does not bind this run')

    pilot_ref=evidence.get('pilot_receipt')
    runtime_ref=evidence.get('pilot_runtime_config')
    inventory_ref=evidence.get('output_inventory')
    pilot_path=_temporary_resource_estimate_path(pilot_ref,repo_root)
    runtime_path=_temporary_resource_estimate_path(runtime_ref,repo_root)
    inventory_path=_temporary_resource_estimate_path(inventory_ref,repo_root)
    pilot=json.loads(pilot_path.read_text(encoding='utf-8'))
    runtime=json.loads(runtime_path.read_text(encoding='utf-8'))
    inventory=json.loads(inventory_path.read_text(encoding='utf-8'))
    pilot_checks={
        'pilot_purpose':pilot.get('purpose')=='preparation_only',
        'pilot_status':pilot.get('status')=='preparation_only_completed',
        'pilot_id':pilot.get('pilot_id')=='rpi-export-writer-pilot-20261019',
        'training_started':pilot.get('training_started') is False,
        'controller_invoked':pilot.get('controller_invoked') is False,
        'gate_report_invoked':pilot.get('gate_report_invoked') is False,
        'global_resource_budget_measured':pilot.get('global_resource_budget_measured') is False,
        'no_manifest':pilot.get('successful_pseudos_manifest_emitted') is False,
        'manifest_sha256':pilot.get('input_manifest_sha256')==digest(manifest_path),
        'runtime_config_sha256':pilot.get('config_sha256')==runtime_ref.get('sha256'),
        'runtime_config_purpose':runtime.get('preparation_only') is True and runtime.get('purpose')=='preparation_only',
        'runtime_config_manifest_sha256':runtime.get('manifest_sha256')==digest(manifest_path),
        'inventory_pilot_id':inventory.get('pilot_id')==pilot.get('pilot_id'),
        'inventory_receipt_sha256':inventory.get('receipt_sha256')==pilot_ref.get('sha256'),
        'inventory_bytes':inventory.get('case_output_bytes')==pilot.get('output_measurements',{}).get('case_output_bytes'),
        'inventory_file_count':inventory.get('case_output_file_count')==pilot.get('output_measurements',{}).get('case_output_files'),
    }
    if not all(pilot_checks.values()):
        raise ValueError('Preparation pilot evidence mismatch: '+', '.join(k for k,v in pilot_checks.items() if not v))

    measured=pilot.get('output_measurements',{})
    timing=pilot.get('timing',{})
    sample_count=pilot.get('sample_count')
    selected_ids=pilot.get('selected_image_ids',[])
    expected_dataset_counts={'ham10000_p1':16,'ham10000_p2':16,'isic2019':16,'isic2020':16}
    if (len(selected_ids)!=64 or len(set(selected_ids))!=64
            or pilot.get('selected_counts_by_dataset')!=expected_dataset_counts
            or pilot.get('input_manifest_count')!=document.get('count')):
        raise ValueError('Preparation pilot sample identity or manifest count is not the reviewed 64-ID sample')
    successful=measured.get('successful_case_count')
    if sample_count!=64 or successful!=61 or measured.get('abstention_count')!=3:
        raise ValueError('Temporary estimate requires the recorded 64-ID pilot result')
    writer_seconds=timing.get('export_writer_wall_seconds')
    total_seconds=timing.get('total_wall_seconds')
    validation_seconds=timing.get('manifest_validation_seconds')
    output_bytes=measured.get('case_output_bytes')
    rss_peak=measured.get('rss_peak_sampled_mb')
    gpu_reserved_peak=measured.get('gpu_reserved_peak_mb')
    if (not all(isinstance(value,(int,float)) and value>0 for value in
                (writer_seconds,total_seconds,validation_seconds,output_bytes,rss_peak,gpu_reserved_peak))
            or successful<=0):
        raise ValueError('Pilot receipt is missing positive timing, output, or memory metrics')
    manifest_count=document.get('count')
    if not isinstance(manifest_count,int) or manifest_count<=0:
        raise ValueError('Validated manifest count is required for the temporary projection')
    projected_output=math.ceil(output_bytes/successful*manifest_count*1.5+1024**3)
    setup_overhead=validation_seconds+max(total_seconds-writer_seconds,0.0)
    projected_seconds=math.ceil((writer_seconds/sample_count*manifest_count+setup_overhead)*1.5)
    projected_rss=math.ceil(rss_peak*1.5*100)/100
    projected_gpu=math.ceil(gpu_reserved_peak*1.5*100)/100

    plan_ref={'path':estimate.get('plan_path'),'sha256':estimate.get('plan_sha256')}
    plan_path=_temporary_resource_estimate_path(plan_ref,repo_root)
    plan=json.loads(plan_path.read_text(encoding='utf-8'))
    config_path=report.get('config_path')
    def resolved_plan_path(value):
        candidate=Path(value)
        candidate=(repo_root/candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
        if not candidate.is_relative_to(repo_root):
            raise ValueError('Temporary estimate plan bindings must stay inside the repository')
        return candidate
    expected_config=resolved_plan_path(config_path)
    expected_gate=resolved_plan_path(gate_path)
    steps=plan.get('steps')
    if (plan.get('schema_version')!=1 or plan.get('protocol')!='w3-four-methods-v8'
            or plan.get('method')!='rpi_net'
            or plan.get('controller_input') is not True or plan.get('run_root')!=estimate.get('run_root')
            or not isinstance(steps,list) or len(steps)!=1):
        raise ValueError('Temporary estimate requires the pinned one-stage RPI plan')
    step=steps[0]
    if (step.get('id')!='01_generate' or step.get('stage')!='generate'
            or resolved_plan_path(step.get('config'))!=expected_config
            or resolved_plan_path(step.get('gate'))!=expected_gate
            or step.get('manifest')!=os.fspath(manifest_path)
            or step.get('out')!=estimate.get('run_root','').rstrip('/')+'/01_generate'):
        raise ValueError('Temporary estimate plan pins do not match the invoked generate stage')

    resources=config.get('resources',{})
    caps=evidence.get('hard_caps',{})
    if any(resources.get(key)!=caps.get(key) for key in
           ('max_output_mb','timeout_seconds','max_rss_mb','max_gpu_memory_mb','gpu_reserve_mb')):
        raise ValueError('Temporary estimate hard caps differ from the run configuration')
    projection=evidence.get('projection',{})
    if (estimate.get('estimated_output_bytes_with_margin')!=projected_output
            or estimate.get('estimated_wall_seconds_with_margin')!=projected_seconds
            or projection.get('estimated_output_bytes_with_margin')!=projected_output
            or projection.get('estimated_wall_seconds_with_margin')!=projected_seconds
            or projection.get('observed_rss_peak_mb_with_50pct_headroom')!=projected_rss
            or projection.get('observed_gpu_reserved_mb_with_50pct_headroom')!=projected_gpu
            or projection.get('estimated_output_bytes_with_margin')>=resources['max_output_mb']*1024*1024
            or projection.get('estimated_wall_seconds_with_margin')>=resources['timeout_seconds']
            or projection.get('observed_rss_peak_mb_with_50pct_headroom',math.inf)>=resources['max_rss_mb']
            or projection.get('observed_gpu_reserved_mb_with_50pct_headroom',math.inf)>=resources['max_gpu_memory_mb']):
        raise ValueError('Temporary estimate exceeds or fails to bind the configured hard caps')
    return True


def gate_report(path,method,manifest_path,*,training=True,config=None,stage=None):
    report=json.loads(Path(path).read_text())
    document=json.loads(Path(manifest_path).read_text())
    if (not isinstance(stage,str) or report.get('stage')!=stage
            or report.get('gate_bound') is not True
            or report.get('execution_enabled') is not True
            or not isinstance(config,dict) or config.get('execution_enabled') is not True):
        raise ValueError('Gate stage, binding, and execution authorization must match')
    protocol=validate_binding(report,document,*([config] if config is not None else []))
    if report.get('method')!=method or report.get('input_manifest_sha256')!=digest(manifest_path):
        raise ValueError('Gate evidence does not match method and manifest')
    estimate_accepted=_validate_temporary_resource_estimate(
        report,method,manifest_path,document,config,training=training,stage=stage,gate_path=path)
    if method=='rpi_net':
        _validate_rpi_gate_review(report,method,manifest_path,config)
    required=('data_verified','independent_anatomical_evaluation_resolved','resource_budget_measured','weights_provenance_verified','smoke_passed')
    waiver = None
    if protocol is not None:
        if config is None:
            raise ValueError('Retrospective gate requires explicit reviewed configuration')
        if report.get('patient_independence_accredited') is not False or report.get('retrospective_protocol_reviewed') is not True:
            raise ValueError('Explicit retrospective review with patient independence unaccredited required')
        if document.get('partition')=='evaluation' and (training or stage!='predict'):
            raise ValueError('Reserved cohort prohibited in training/generation/refinement')
        required=tuple(k for k in required if k!='independent_anatomical_evaluation_resolved')
        if config is not None and report.get('config_sha256')!=_json_hash(config):
            raise ValueError('Gate does not bind the reviewed configuration')
    if (training and method == 'usl_ccam' and stage == 'ccam' and config is not None
            and config.get('ccam_variant') in ('ccam_stabilized_v1', 'ccam_direct_v1', 'ccam_principled_v1')):
        variant = config.get('ccam_variant')
        declared = config.get('admission_waiver')
        waiver = report.get('admission_waiver')
        if (not isinstance(declared, dict) or waiver != declared
                or declared.get('scope') != {'method': 'usl_net', 'stage': 'ccam',
                                              'variant': variant}
                or declared.get('waived_checks') != ['resource_budget_measured', 'smoke_passed']
                or not isinstance(declared.get('authorization_note'), str)
                or not declared['authorization_note'].strip()):
            raise ValueError(f'Explicit CCAM {variant} admission waiver required')
        # These are scoped waivers, never evidence that the checks passed.
        required = tuple(key for key in required
                         if key not in {'resource_budget_measured', 'smoke_passed'})
    if not training:required=tuple(k for k in required if k!='independent_anatomical_evaluation_resolved')
    if estimate_accepted:required=tuple(k for k in required if k!='resource_budget_measured')
    if any(report.get(k) is not True for k in required):raise ValueError('Real training remains gated: '+','.join(k for k in required if report.get(k) is not True))
    if waiver is not None:
        if report.get('resource_budget_measured') is True or report.get('smoke_passed') is True:
            raise ValueError('Waived checks must remain explicitly unverified in the gate')
    if not report.get('verification_revision'):raise ValueError('Gate evidence revision required')
    return report


def _validate_rpi_gate_review(report,method,manifest_path,config):
    configured_stages=config.get('stages')
    if not isinstance(configured_stages,list) or report.get('stage') not in configured_stages:
        raise ValueError('RPI gate stage is not enabled by its configuration')
    gate_id=report.get('gate_id')
    reference=report.get('gate_review_receipt')
    if not isinstance(gate_id,str) or not gate_id or not isinstance(reference,dict):
        raise ValueError('RPI gate ID and reviewed receipt required')
    receipt_relative=reference.get('path')
    if not isinstance(receipt_relative,str) or Path(receipt_relative).is_absolute():
        raise ValueError('RPI review receipt path must be repository-relative')
    repo_root=Path(__file__).resolve().parents[4]
    receipt_path=(repo_root/receipt_relative).resolve()
    if not receipt_path.is_relative_to(repo_root):
        raise ValueError('RPI review receipt must remain inside the repository')
    if not isinstance(reference.get('sha256'),str) or digest(receipt_path)!=reference['sha256']:
        raise ValueError('RPI review receipt SHA-256 mismatch')
    receipt=json.loads(receipt_path.read_text())
    if (receipt.get('schema_version')!=1 or receipt.get('method')!=method
            or not isinstance(receipt.get('review_id_kind'),str)
            or not receipt['review_id_kind'].strip()
            or not isinstance(receipt.get('review_id'),str)
            or not receipt['review_id'].strip()
            or report.get('verification_revision')!=receipt['review_id']):
        raise ValueError('RPI review receipt identity mismatch')
    if report.get('method')!=method or report.get('gate_id') not in receipt.get('supported_predicates',{}) \
            or report.get('gate_id') not in receipt.get('remaining_false_predicates',{}):
        raise ValueError('RPI gate ID is absent from the reviewed receipt')

    input_path=report.get('input_manifest_path')
    input_sha=report.get('input_manifest_sha256')
    if input_path!=os.fspath(manifest_path) or input_sha!=digest(manifest_path):
        raise ValueError('RPI gate manifest path/hash does not match the supplied manifest')
    manifest_matches=[entry for entry in receipt.get('input_manifests',{}).values()
                      if isinstance(entry,dict) and entry.get('path')==input_path
                      and entry.get('sha256')==input_sha]
    if not manifest_matches:
        raise ValueError('RPI manifest is not bound by the review receipt')

    config_binding=receipt.get('configuration_bindings',{}).get(gate_id)
    config_path=report.get('config_path')
    config_sha=_json_hash(config)
    if (not isinstance(config_binding,dict) or not isinstance(config_path,str)
            or config_binding.get('path')!=config_path
            or config_binding.get('canonical_sha256')!=config_sha
            or report.get('config_sha256')!=config_sha):
        raise ValueError('RPI gate configuration does not match the reviewed binding')

    evaluation_protocol=report.get('evaluation_protocol')
    if evaluation_protocol is not None:
        accepted=receipt.get('protocol_acceptance')
        if (not isinstance(accepted,dict)
                or evaluation_protocol.get('path')!=accepted.get('protocol_path')
                or evaluation_protocol.get('sha256')!=accepted.get('protocol_sha256')
                or evaluation_protocol.get('protocol_id')!=accepted.get('protocol_id')):
            raise ValueError('RPI evaluation protocol does not match the reviewed acceptance')

    supported=receipt['supported_predicates'][gate_id]
    remaining=receipt['remaining_false_predicates'][gate_id]
    if not isinstance(supported,dict) or not isinstance(remaining,list):
        raise ValueError('RPI receipt predicate declarations are malformed')
    supported_flags={key for key,value in supported.items() if type(value)is bool}
    if any(value is not True for key,value in supported.items() if type(value)is bool):
        raise ValueError('RPI supported predicates must be explicitly true')
    if any(not isinstance(key,str) for key in remaining) or len(set(remaining))!=len(remaining):
        raise ValueError('RPI remaining-false predicates are malformed')
    gate_flags={key for key,value in report.items() if type(value)is bool}
    accounted=supported_flags|set(remaining)
    if gate_flags!=accounted:
        raise ValueError('RPI gate contains missing or unaccounted predicate flags')
    if any(report.get(key)is not True for key in supported_flags):
        raise ValueError('RPI gate claims evidence not supported by its review receipt')
    if any(report.get(key)is not False for key in remaining):
        raise ValueError('RPI gate contradicts a remaining-false review predicate')


def model_for(method):
    if method=='usl_net':
        from ..usl_net.model import USLStudent
        return USLStudent()
    if method=='rpi_net':
        from ..rpi_net.model import RPINet
        return RPINet()
    if method=='tridermnet_hago':
        from ..tridermnet_hago.model import TriDermNet
        return TriDermNet()
    raise ValueError('SLED is an image-wise master; it has no gradient-training stage')


def _json_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),default=str).encode()).hexdigest()


def _state_hash(state):
    h=hashlib.sha256()
    for name,tensor in sorted(state.items()):
        h.update(name.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rng_state(loader_generator):
    ns=np.random.get_state()
    return {'python':random.getstate(),'numpy':{'name':ns[0],'keys':torch.from_numpy(ns[1].copy()),
            'position':int(ns[2]),'has_gauss':int(ns[3]),'cached_gaussian':float(ns[4])},
            'torch_cpu':torch.get_rng_state(),
            'torch_cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'loader':loader_generator.get_state()}


def restore_rng(state,loader_generator):
    random.setstate(tuple(state['python']))
    ns=state['numpy']
    np.random.set_state((ns['name'],ns['keys'].cpu().numpy().astype(np.uint32),int(ns['position']),
                         int(ns['has_gauss']),float(ns['cached_gaussian'])))
    torch.set_rng_state(state['torch_cpu'].cpu())
    if torch.cuda.is_available() and state.get('torch_cuda'):torch.cuda.set_rng_state_all(state['torch_cuda'])
    loader_generator.set_state(state['loader'].cpu())


def atomic_checkpoint(path,payload):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    torch.save(payload,tmp)
    os.replace(tmp,path)


class ResumableRandomSampler(Sampler):
    """Epoch permutation with a persisted cursor; paired augmentation is index/epoch seeded."""
    def __init__(self,size,seed):
        self.size=size;self.seed=seed;self.epoch=None;self.permutation=None;self.cursor=0
    def set_epoch(self,epoch):
        if self.epoch!=epoch:
            generator=torch.Generator().manual_seed(self.seed+epoch)
            self.permutation=torch.randperm(self.size,generator=generator)
            self.cursor=0;self.epoch=epoch
    def __iter__(self):
        while self.cursor<self.size:
            value=int(self.permutation[self.cursor]);self.cursor+=1
            yield value
    def __len__(self):return self.size-self.cursor
    def state_dict(self):return {'epoch':self.epoch,'permutation':self.permutation,'cursor':self.cursor}
    def load_state_dict(self,state):
        permutation=state.get('permutation')
        if not torch.is_tensor(permutation) or permutation.numel()!=self.size or sorted(permutation.tolist())!=list(range(self.size)):
            raise ValueError('Checkpoint sampler permutation is invalid')
        cursor=state.get('cursor')
        if type(cursor)is not int or not 0<=cursor<=self.size:raise ValueError('Checkpoint sampler cursor is invalid')
        self.epoch=state.get('epoch');self.permutation=permutation.long();self.cursor=cursor


def fit(method,manifest_path,out,config,gate_path,*,sink=None,initial=None,revision=None,resume=False,tracking_run_id=None,source_hashes=None):
    """No expert/diagnostic arguments; no split rebuilding or automatic downloads."""
    global _STOP_REQUESTED
    _STOP_REQUESTED=False
    expected_pseudo_method=None
    if method=='tridermnet_hago':
        expected_pseudo_method=config.get('pseudo_teacher_method')
        pinned_manifest_sha=config.get('pseudo_manifest_sha256')
        if expected_pseudo_method not in {'sled','usl_net','rpi_net'}:
            raise ValueError('TriDerm requires a frozen pseudo_teacher_method from SLED, USL-Net, or RPI-Net')
        if pinned_manifest_sha!=digest(manifest_path):
            raise ValueError('TriDerm pseudo manifest hash is not pinned in its reviewed configuration')
    gate_report(gate_path,method,manifest_path,config=config,stage='fit')
    sources=4 if method=='rpi_net' else 1
    document=read_manifest(manifest_path,need_pseudos=True,sources=sources,training=True,
                           expected_pseudo_method=expected_pseudo_method,purpose='fit')
    out=Path(out);resume_path=out/'resume.pt'
    if resume:
        if not out.is_dir() or not resume_path.is_file():raise ValueError('--resume requires an existing fit directory and intact resume.pt')
    elif out.exists():raise ValueError('New run directory required; use --resume only with an intact checkpoint')
    epochs=config.get('epochs');batch=config.get('batch_size');size=config.get('resolution',224)
    if type(epochs)is not int or epochs<1 or type(batch)is not int or batch<1:raise ValueError('Explicit positive epoch/batch budget required')
    seed=config.get('seed',42);seed_all(seed);device=prepare_device(config)
    model=model_for(method).to(device)
    checkpoint_path=config.get('initial_checkpoint')
    provenance_path=config.get('initial_checkpoint_provenance')
    if bool(checkpoint_path)!=bool(provenance_path):
        raise ValueError('Iterative initialization requires both checkpoint and provenance paths')
    if initial is not None:
        raise ValueError('Raw initial state dictionaries are disabled; use a reviewed V8 checkpoint with provenance')
    if checkpoint_path:
        load_reviewed(model,checkpoint_path,provenance_path,expected_method=method,
                      required_protocol='w3-four-methods-v8',device=device,
                      **checkpoint_requirements(config,'initial_checkpoint'))
    initial_hash=_state_hash(model.state_dict())
    dataset=make_dataset(document,size,sources,paired_flip=True,seed=seed,hair_removal=config.get('hair_removal',False))
    sampler=ResumableRandomSampler(len(dataset),seed)
    loader_generator=torch.Generator().manual_seed(seed)
    num_workers=int(config.get('num_workers',0))
    loader=DataLoader(dataset,batch_size=batch,sampler=sampler,num_workers=num_workers,generator=loader_generator)
    base_lr=min(float(config.get('learning_rate',1e-4)),1e-4)
    warmup_steps=int(config.get('warmup_steps',min(100,max(5,len(loader)//10))))
    max_grad_norm=float(config.get('max_grad_norm',1.0))
    optimizer=torch.optim.AdamW(model.parameters(),lr=base_lr,weight_decay=config.get('weight_decay',1e-5))
    hago=None
    if method=='tridermnet_hago':
        from ..tridermnet_hago.hago import HAGO
        hago=HAGO(model,optimizer,**config.get('hago',{}))
    revision=revision or subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    identity={'method':method,'revision':revision,'config_sha256':_json_hash(config),
              'manifest_sha256':digest(manifest_path),'gate_sha256':digest(gate_path),
              'initialization_sha256':initial_hash,'architecture':model.__class__.__module__+'.'+model.__class__.__qualname__,
              'tracking_run_id':tracking_run_id,'source_hashes_sha256':_json_hash(source_hashes or {}),
              **protocol_metadata(document)}
    checkpoint_every=config.get('checkpoint_every_steps',100)
    if type(checkpoint_every)is not int or checkpoint_every<1:raise ValueError('checkpoint_every_steps must be a positive integer')
    if resume:
        payload=torch.load(resume_path,map_location=device,weights_only=True)
        if payload.get('identity')!=identity:raise ValueError('Resume checkpoint identity mismatch: code, config, gate, data, initialization or architecture changed')
        model.load_state_dict(payload['model'],strict=True);optimizer.load_state_dict(payload['optimizer'])
        if hago is not None:
            if payload.get('hago_step_number') is None:raise ValueError('HAGO state missing from resume checkpoint')
            hago.step_number=int(payload['hago_step_number'])
        epoch=int(payload['epoch']);global_step=int(payload['global_step'])
        sampler.load_state_dict(payload['sampler']);restore_rng(payload['rng'],loader_generator)
        losses=list(payload.get('epoch_losses',[]));results=list(payload.get('results',[]));hago_metrics=list(payload.get('hago_metrics',[]))
        samples_observed=int(payload.get('samples_observed',0))
        samples_used=int(payload.get('samples_used',0))
        samples_skipped_invalid=int(payload.get('samples_skipped_invalid',0))
        if epoch<0 or epoch>epochs:raise ValueError('Checkpoint epoch exceeds configured budget')
    else:
        out.mkdir(parents=True);(out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
        epoch=0;global_step=0;losses=[];results=[];hago_metrics=[]
        samples_observed=0;samples_used=0;samples_skipped_invalid=0
    def save_resume():
        atomic_checkpoint(resume_path,{'identity':identity,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
            'epoch':epoch,'global_step':global_step,'sampler':sampler.state_dict(),'epoch_losses':losses,
            'results':results,'hago_metrics':hago_metrics,'rng':rng_state(loader_generator),
            'samples_observed':samples_observed,'samples_used':samples_used,
            'samples_skipped_invalid':samples_skipped_invalid,
            'hago_step_number':None if hago is None else hago.step_number})
    if not resume:
        sampler.set_epoch(epoch)
        save_resume()
    while epoch<epochs:
        model.train();dataset.set_epoch(epoch);start=time.monotonic()
        sampler.set_epoch(epoch)
        for item in loader:
            image,target,valid=(item[k].to(device) for k in ('image','target','valid'))
            valid_samples=valid.flatten(1).any(1)
            samples_observed+=image.shape[0]
            samples_used+=int(valid_samples.sum())
            samples_skipped_invalid+=int((~valid_samples).sum())
            if not bool(valid_samples.any()):continue
            image,target,valid=(value[valid_samples] for value in (image,target,valid))
            if warmup_steps>0:
                warmup_scale=min(1.0,(global_step+1)/float(warmup_steps))
                for group in optimizer.param_groups:group['lr']=base_lr*warmup_scale
            optimizer.zero_grad(set_to_none=True)
            if method=='rpi_net':
                from ..rpi_net.loss import dynamic_uncertainty_loss
                outputs=model(image,target);loss,_=dynamic_uncertainty_loss(outputs['logits'],target,outputs['sigma'],valid,
                                                                           detach_alpha=config.get('detach_alpha',True),
                                                                           sigma_bounds=tuple(config.get('sigma_bounds',(-4.,4.))))
            elif method=='usl_net':
                outputs=model(image);loss=model.loss(outputs,target,valid)
            else:
                from ..tridermnet_hago.loss import losses as triderm_losses
                outputs=model(image);tasks=triderm_losses(outputs,target,valid)
                loss=tasks['segmentation']+tasks['coverage']
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            if hago is not None:
                hago_metrics.append(hago.step(tasks['segmentation'],tasks['coverage'],outputs['coverage_logits'],epoch))
            else:
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('Nonfinite gradient')
                if max_grad_norm>0:torch.nn.utils.clip_grad_norm_(model.parameters(),max_grad_norm)
                optimizer.step()
            losses.append(float(loss.detach()));global_step+=1
            if global_step%checkpoint_every==0:save_resume()
            if _STOP_REQUESTED:
                save_resume()
                raise InterruptedError('Training stopped at a safe batch boundary; resume.pt is current')
        if not losses:raise ValueError('No valid training samples remained in epoch; no model update was performed')
        record={'epoch':epoch+1,'step':global_step,'mean_loss':float(np.mean(losses)),
                'elapsed_seconds':time.monotonic()-start,'sample_count':len(dataset),
                'samples_observed':samples_observed,'samples_used':samples_used,
                'samples_skipped_invalid':samples_skipped_invalid}
        if hago is not None:
            record['hago_warmup_fraction']=float(np.mean([m['warmup'] for m in hago_metrics])) if hago_metrics else 0.
            weights=[m['segmentation_weight'] for m in hago_metrics if not m['warmup']]
            entropies=[m['entropy'] for m in hago_metrics if 'entropy' in m]
            record['hago_segmentation_weight_mean']=float(np.mean(weights)) if weights else None
            record['hago_entropy_mean']=float(np.mean(entropies)) if entropies else None
            record['hago_noise_fraction']=float(np.mean([m['noise_applied'] for m in hago_metrics])) if hago_metrics else 0.
        results.append(record);epoch+=1;losses=[];hago_metrics=[]
        samples_observed=0;samples_used=0;samples_skipped_invalid=0
        save_resume()
        metrics_tmp=out/'metrics.jsonl.tmp'
        metrics_tmp.write_text(''.join(json.dumps(row)+'\n' for row in results))
        os.replace(metrics_tmp,out/'metrics.jsonl')
        if sink is not None:sink.log(record)
    save_checkpoint(model,out/'final.pt',method=method,revision=revision,manifest_sha=digest(manifest_path),extra={'epochs':epochs,'steps':global_step,'initialization_sha256':initial_hash,
                                                                        'initial_checkpoint':str(checkpoint_path) if checkpoint_path else None,
                                                                        **protocol_metadata(document)},
                    lineage=training_lineage(document,manifest_path,gate_path))
    return results
