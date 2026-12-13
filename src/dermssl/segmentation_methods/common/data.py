"""Frozen eligible manifests, hashed RGB/pseudos, and paired geometry for v8."""
from __future__ import annotations
from pathlib import Path
import hashlib,json,logging,threading
from contextlib import contextmanager
import numpy as np
from PIL import Image,ImageFile
from .protocol import (FRESH_POOL_CONTRACT, FRESH_POOL_ROW_FIELDS,
                       POOL_V2_RETROSPECTIVE_CONTRACT, validate_binding,
                       validate_fresh_pool_contract, validate_pool_v2_retrospective_contract,
                       validate_v2_shared_pool_contract,
                       cohort_digest, is_accepted_abstention_subset)
from .manifest_envelopes import validate_source_binding


FORBIDDEN={'diagnosis','diagnostic_label','class_label','expert_mask','ground_truth','phototype','ita'}
ALLOWED={'image_id','dataset','image_path','image_sha256','pseudo_paths','pseudo_sha256s',
         'pseudo_provenance','valid_path','valid_sha256'}
LOGGER=logging.getLogger(__name__)
_PIL_DECODE_LOCK=threading.RLock()


@contextmanager
def strict_pillow_decode():
    """Serialize a strict Pillow decode against permissive truncated RGB reads."""
    with _PIL_DECODE_LOCK:
        previous_truncated_setting=ImageFile.LOAD_TRUNCATED_IMAGES
        try:
            ImageFile.LOAD_TRUNCATED_IMAGES=False
            yield
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES=previous_truncated_setting


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def _protocol_group_provenance_valid(proof, protocol, pool_contract):
    """Accept the v2 source receipt's group-preservation claim without patient accreditation."""
    if protocol is None:
        return proof.get('patient_lesion_groups_preserved') is True
    if proof.get('patient_independence_accredited') is not False:
        return False
    group_claim = proof.get('patient_lesion_groups_preserved')
    if group_claim is False:
        return True
    if (group_claim is not True
            or pool_contract != POOL_V2_RETROSPECTIVE_CONTRACT
            or protocol.get('learning_pool_contract') != POOL_V2_RETROSPECTIVE_CONTRACT):
        return False
    return all(proof.get(key) == POOL_V2_RETROSPECTIVE_CONTRACT[value]
               for key, value in (
                   ('source_manifest_sha256', 'source_pool_manifest_sha256'),
                   ('source_receipt_sha256', 'source_receipt_sha256'),
                   ('exclusions_sha256', 'source_exclusions_sha256')))


def read_manifest(path, *, need_pseudos=False, sources=1, training=False, expected_pseudo_method=None, purpose=None):
    document=json.loads(Path(path).read_text())
    return validate_manifest_document(document,need_pseudos=need_pseudos,sources=sources,
                                      training=training,expected_pseudo_method=expected_pseudo_method,purpose=purpose)


def validate_manifest_document(document, *, need_pseudos=False, sources=1, training=False, expected_pseudo_method=None, purpose=None):
    if not isinstance(document,dict) or set(document)-{'schema_version','partition','count','eligibility','records','evaluation_protocol','pool_contract','source_manifest','evaluation_scope','execution_enabled','execution_ready','launch_ready','training_started','patient_independence_accredited'} or document.get('schema_version')!=1:
        raise ValueError('Versioned eligible-pool manifest required; no directory scan or implicit resplit')
    if 'source_manifest' in document:
        validate_source_binding(document)
    protocol=validate_binding(document)
    pool_contract=document.get('pool_contract')
    v2_shared_pool=(isinstance(pool_contract,dict)
                    and pool_contract.get('contract_id')=='classification_split_master_v2')
    v2_retrospective=(isinstance(pool_contract,dict)
                      and pool_contract.get('contract_id') ==
                      'classification_split_master_v2_isic2018_task1_2594')
    if v2_retrospective and protocol is None:
        raise ValueError('Pool-v2 manifests require an explicitly reviewed retrospective protocol')
    if (pool_contract is not None and not v2_shared_pool and not v2_retrospective
            and pool_contract != FRESH_POOL_CONTRACT):
        raise ValueError('Unknown or mismatched frozen learning-pool contract')
    reserved=document.get('partition')=='evaluation'
    if reserved and (protocol is None or purpose!='predict' or training or need_pseudos):
        raise ValueError('Reserved evaluation images are allowed only for final prediction')
    if reserved:
        scope = document.get('evaluation_scope')
        if (not isinstance(scope, dict)
                or scope.get('purpose') != 'retrospective_descriptive_image_level_scoring_only'
                or scope.get('selection_or_threshold_tuning') is not False
                or scope.get('holdout_novelty') is not False
                or scope.get('patient_independence_accredited') is not False):
            raise ValueError('Reserved evaluation scope must remain descriptive and image-level')
    if (not reserved and document.get('partition') not in {'train','development'}) or (training and document['partition']!='train'):
        raise ValueError('Only frozen training/development inputs allowed; target_test/evaluation excluded')
    proof=document.get('eligibility',{})
    groups_ok=_protocol_group_provenance_valid(proof, protocol, pool_contract)
    dedup_ok=proof.get('deduplication_preserved') is True
    accepted=protocol is not None and protocol.get('accepted_data_policy') is not None
    fresh_pool=(protocol is not None and protocol.get('learning_pool_contract') is not None
                and protocol['learning_pool_contract'].get('contract_id') !=
                'classification_split_master_v2_isic2018_task1_2594')
    learning_pool_contract = protocol.get('learning_pool_contract') if protocol is not None else None
    retrospective_pool=(isinstance(learning_pool_contract, dict)
                        and learning_pool_contract.get('contract_id') ==
                        'classification_split_master_v2_isic2018_task1_2594')
    rows=document.get('records',[])
    has_pseudos=need_pseudos or all(isinstance(r,dict) and 'pseudo_paths' in r for r in rows)
    if v2_shared_pool:
        image_rows=[]
        for row in rows:
            if (not isinstance(row,dict)
                    or not FRESH_POOL_ROW_FIELDS.issubset(row)):
                raise ValueError('V2 shared-pool rows are missing original image identity fields')
            image_rows.append({key:row[key] for key in FRESH_POOL_ROW_FIELDS})
        validate_v2_shared_pool_contract(pool_contract, records=image_rows)
        if (proof.get('source_manifest_sha256') != pool_contract['source_pool_manifest_sha256']
                or proof.get('source_receipt_sha256') != pool_contract['source_receipt_sha256']
                or proof.get('exclusions_sha256') != pool_contract['source_exclusions_sha256']):
            raise ValueError('V2 shared-pool source, split receipt, or exclusions hash mismatch')
    if retrospective_pool:
        contract = protocol['learning_pool_contract']
        if pool_contract != contract:
            raise ValueError('Manifest pool-v2 contract differs from reviewed protocol')
        if not reserved:
            pins = {
                'source_manifest_sha256': contract['source_pool_manifest_sha256'],
                'source_receipt_sha256': contract['source_receipt_sha256'],
                'exclusions_sha256': contract['source_exclusions_sha256'],
            }
            if any(proof.get(key) != value for key, value in pins.items()):
                raise ValueError('Pool-v2 selection source, receipt, or exclusions hash mismatch')
        if not reserved:
            image_rows = [{key: row[key] for key in FRESH_POOL_ROW_FIELDS}
                          for row in rows if isinstance(row, dict)
                          and FRESH_POOL_ROW_FIELDS.issubset(row)]
            if len(image_rows) != len(rows):
                raise ValueError('Pool-v2 selection rows are missing original image identity fields')
            validate_pool_v2_retrospective_contract(contract, records=image_rows)
        elif (document.get('count') != contract['evaluation_count']
              or cohort_digest(rows) != contract['evaluation_cohort_sha256']):
            raise ValueError('Pool-v2 full-cohort evaluation image identity/count mismatch')
    if fresh_pool:
        validate_fresh_pool_contract(protocol['learning_pool_contract'])
        if (not has_pseudos and document.get('pool_contract') != FRESH_POOL_CONTRACT):
            raise ValueError('Learning manifest is not bound to the reviewed fresh-pool contract')
        if document.get('pool_contract') is not None and document['pool_contract'] != FRESH_POOL_CONTRACT:
            raise ValueError('Learning manifest fresh-pool contract mismatch')
        if (proof.get('source_manifest_sha256') != FRESH_POOL_CONTRACT['source_pool_manifest_sha256']
                or proof.get('source_receipt_sha256') != FRESH_POOL_CONTRACT['source_receipt_sha256']
                or proof.get('exclusions_sha256') != FRESH_POOL_CONTRACT['exclusions_sha256']):
            raise ValueError('Fresh-pool source manifest, receipt, or exclusions hash mismatch')
    if accepted and not reserved:
        dedup_ok=(proof.get('deduplication_preserved') is False
                  and proof.get('duplicates_identity_verified') is False
                  and proof.get('exposure_review_complete') is False
                  and proof.get('global_clinical_identity_complete') is False
                  and proof.get('conservative_exclusion_status') == 'accepted_conservative_eligibility')
    if not reserved and (proof.get('verified') is not True
                         or proof.get('excludes_target_test') is not True
                         or not groups_ok or not dedup_ok):
        raise ValueError('Explicit verified eligibility, exclusions and preserved groups required')
    if not reserved:
        for key in ('source_manifest_sha256','exclusions_sha256','verification_revision'):
            if not isinstance(proof.get(key),str) or not proof[key]: raise ValueError('Eligibility provenance incomplete')
    if not rows or document.get('count')!=len(rows) or len({r.get('image_id') for r in rows})!=len(rows):
        raise ValueError('Nonempty fixed count and unique original IDs required')
    if fresh_pool and not has_pseudos:
        counts={dataset: sum(row.get('dataset') == dataset for row in rows)
                for dataset in FRESH_POOL_CONTRACT['dataset_counts']}
        validate_fresh_pool_contract(
            FRESH_POOL_CONTRACT,
            row_count=len(rows),
            dataset_counts=counts,
            evaluation_manifest_sha256=FRESH_POOL_CONTRACT['evaluation_manifest_sha256'],
            evaluation_count=FRESH_POOL_CONTRACT['evaluation_count'],
        )
    for r in rows:
        if (accepted or fresh_pool or v2_shared_pool or retrospective_pool) and not has_pseudos and set(r)!=FRESH_POOL_ROW_FIELDS:
            raise ValueError('Accepted original-image manifest requires exact image-only fields')
        if reserved and set(r)-{'image_id','dataset','image_path','image_sha256'}:
            raise ValueError('Reserved prediction manifest permits original images only; no expert masks or pseudos')
        if set(r)-ALLOWED or not {'image_id','dataset','image_path','image_sha256'}<=set(r):
            raise ValueError('Only original-image and pseudo provenance fields allowed')
        if not isinstance(r['image_id'],str) or not r['image_id']:raise ValueError('Nonempty string image ID required')
        if need_pseudos:
            paths=r.get('pseudo_paths',[]); hashes=r.get('pseudo_sha256s',[])
            if len(paths)!=sources or len(hashes)!=sources:raise ValueError('Required pseudo sources missing')
            origins=r.get('pseudo_provenance',[])
            if len(origins)!=sources:raise ValueError('Every pseudo source needs provenance')
            for origin in origins:
                if expected_pseudo_method is not None and origin.get('method')!=expected_pseudo_method:
                    raise ValueError('Pseudo-label producer differs from the frozen method configuration')
                if origin.get('uses_expert_masks') is not False or origin.get('uses_diagnoses') is not False:
                    raise ValueError('Expert/diagnostic supervision prohibited in W3')
                if not origin.get('producer_revision') or not origin.get('method'):raise ValueError('Pseudo producer identity missing')
    def _verify_row_hashes(r):
        if digest(r['image_path'])!=r['image_sha256']:raise ValueError('Original-image hash mismatch')
        if 'valid_path' in r and digest(r['valid_path'])!=r.get('valid_sha256'):raise ValueError('Validity hash mismatch')
        if need_pseudos:
            paths=r.get('pseudo_paths',[]); hashes=r.get('pseudo_sha256s',[])
            if any(digest(p)!=h for p,h in zip(paths,hashes,strict=True)):raise ValueError('Pseudo-label hash mismatch')
    if len(rows)>64:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=16) as pool:
            for _ in pool.map(_verify_row_hashes,rows):
                pass
    else:
        for r in rows:_verify_row_hashes(r)
    if accepted and not reserved and document['partition']!='train':
        raise ValueError('Accepted learning cohort is frozen only for training')
    if accepted and reserved and len({r['image_sha256'] for r in rows}) != len(rows):
        raise ValueError('Duplicate original-image bytes in accepted evaluation cohort')
    if reserved and cohort_digest(rows)!=protocol['evaluation_cohort_sha256']:
        raise ValueError('Evaluation cohort differs from the frozen protocol')
    if protocol is not None and not reserved:
        if (cohort_digest(rows) not in protocol['learning_cohort_sha256s']
                and not (has_pseudos and is_accepted_abstention_subset(rows, protocol))):
            raise ValueError('Learning cohort is not frozen in the reviewed protocol')
        reserved_ids={r['image_id'] for r in protocol['reserved_images']}
        reserved_hashes={r['image_sha256'] for r in protocol['reserved_images']}
        if any(r['image_id'] in reserved_ids or r['image_sha256'] in reserved_hashes for r in rows):
            raise ValueError('Reserved image ID or identical content appears in learning')
    return document


def rgb_tensor_array(row,size,*,hair_removal=False):
    rgb,image_valid=load_rgb_tensor_array(row,size,hair_removal=hair_removal)
    if not image_valid:raise ValueError(f"Original image could not be decoded: {row['image_id']}")
    return rgb


def load_rgb_tensor_array(row,size,*,hair_removal=False):
    if digest(row['image_path'])!=row['image_sha256']:raise ValueError('Original changed during run')
    try:
        with _PIL_DECODE_LOCK:
            previous_truncated_setting=ImageFile.LOAD_TRUNCATED_IMAGES
            try:
                ImageFile.LOAD_TRUNCATED_IMAGES=True
                with Image.open(row['image_path']) as image:
                    arr=np.asarray(image.convert('RGB').resize((size,size),resample=Image.Resampling.BILINEAR))
                    if hair_removal:
                        from .hair import remove_hair
                        arr, _ = remove_hair(arr)
                    rgb=arr.astype(np.float32)/255
            finally:
                ImageFile.LOAD_TRUNCATED_IMAGES=previous_truncated_setting
        return rgb.transpose(2,0,1).copy(),True
    except (OSError,ValueError,Image.DecompressionBombError) as error:
        LOGGER.warning('Invalid image sample image_id=%s path=%s: %s',row.get('image_id'),row['image_path'],error)
        return np.zeros((3,size,size),dtype=np.float32),False


def _array(path):
    value=np.load(path,allow_pickle=False)
    if not isinstance(value,np.ndarray) or value.ndim!=2 or not np.isfinite(value).all():
        raise ValueError('Finite numeric 2D NPY maps required')
    return value


def pseudo_array(row,size,sources):
    maps=[]
    for path,sha in zip(row['pseudo_paths'],row['pseudo_sha256s'],strict=True):
        if digest(path)!=sha:raise ValueError('Pseudo changed during run')
        value=_array(path).astype(np.float32)
        if sources==1 and not np.isin(value,[0,.5,1]).all():raise ValueError('Single-source pseudo must encode 0/.5/1')
        if (value<0).any() or (value>1).any():raise ValueError('Pseudo targets must be in [0,1]')
        if value.shape!=(size,size):
            value=np.asarray(Image.fromarray(value).resize((size,size),Image.Resampling.NEAREST))
        maps.append(value)
    if len(maps)!=sources:raise ValueError('Incorrect number of pseudo maps')
    return np.stack(maps).copy()


def valid_array(row,size):
    if 'valid_path' not in row:return np.ones((1,size,size),dtype=np.float32)
    if digest(row['valid_path'])!=row['valid_sha256']:raise ValueError('Validity changed during run')
    value=_array(row['valid_path'])
    if not np.isin(value,[0,1]).all():raise ValueError('Binary validity map required')
    if value.shape!=(size,size):
        value=np.asarray(Image.fromarray(value.astype(np.uint8)).resize((size,size),Image.Resampling.NEAREST))
    return value[None].astype(np.float32)


class FrozenPseudoDataset:
    def __init__(self,document,size=224,sources=1,paired_flip=False,seed=42,hair_removal=False):
        self.records=document['records']
        self.size=size
        self.sources=sources
        self.paired_flip=paired_flip
        self.seed=seed
        self.epoch=0
        self.hair_removal=hair_removal
    def __len__(self):return len(self.records)
    def set_epoch(self,epoch):self.epoch=epoch
    def __getitem__(self,index):
        import torch
        r=self.records[index];rgb,image_valid=load_rgb_tensor_array(r,self.size,hair_removal=self.hair_removal)
        target=pseudo_array(r,self.size,self.sources);valid=valid_array(r,self.size)
        if not image_valid:valid.fill(0)
        # RNG by epoch/index: same paired geometry, no global RNG mutation.
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,self.epoch,index]))
        if self.paired_flip:
            for axis in (-1,-2):
                if rng.random()<.5:
                    rgb=np.flip(rgb,axis).copy();target=np.flip(target,axis).copy();valid=np.flip(valid,axis).copy()
        return {'image':torch.from_numpy(rgb),'target':torch.from_numpy(target),'valid':torch.from_numpy(valid)}
    def __getitems__(self,indices):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(self.__getitem__,indices))


def make_dataset(document,size=224,sources=1,paired_flip=False,seed=42,hair_removal=False):
    return FrozenPseudoDataset(document,size=size,sources=sources,paired_flip=paired_flip,seed=seed,hair_removal=hair_removal)
