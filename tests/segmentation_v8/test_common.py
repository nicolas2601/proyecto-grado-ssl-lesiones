import unittest,json,tempfile,os
from pathlib import Path
from unittest.mock import patch
import threading
import numpy as np
from PIL import Image,ImageFile
import torch
from torch import nn
from dermssl.segmentation_methods.common.data import (read_manifest,digest,make_dataset,
    rgb_tensor_array)
from dermssl.segmentation_methods.common.training import gate_report,fit
from dermssl.segmentation_methods.common.losses import masked_bce
from dermssl.segmentation_methods.common.checkpoints import save_checkpoint,load_reviewed


class CommonTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.rows=[]
        for i in range(2):
            image=self.root/f'image{i}.png';mask=np.zeros((8,8),np.float32);mask[1:5,2:6]=1
            rgb=np.repeat((mask*255).astype(np.uint8)[...,None],3,axis=2);rgb[:,:,1]=i
            Image.fromarray(rgb).save(image);pseudo=self.root/f'pseudo{i}.npy';np.save(pseudo,mask)
            self.rows.append({'image_id':str(i),'dataset':'synthetic','image_path':str(image),'image_sha256':digest(image),
                              'pseudo_paths':[str(pseudo)],'pseudo_sha256s':[digest(pseudo)],
                              'pseudo_provenance':[{'method':'synthetic','producer_revision':'a'*40,'uses_expert_masks':False,'uses_diagnoses':False}]})
        self.doc={'schema_version':1,'partition':'train','count':2,'eligibility':{'verified':True,'excludes_target_test':True,
                 'patient_lesion_groups_preserved':True,'deduplication_preserved':True,'source_manifest_sha256':'a'*64,
                 'exclusions_sha256':'b'*64,'verification_revision':'c'*40},'records':self.rows}
        self.path=self.root/'manifest.json';self.write()
    def tearDown(self):self.temp.cleanup()
    def write(self):self.path.write_text(json.dumps(self.doc))

    def test_abstention_record_has_stable_provenance_without_inventing_source(self):
        from dermssl.segmentation_methods.common.inference import _abstention_record
        from dermssl.w3_components import DegenerateCase

        error=DegenerateCase('No between-class contrast at this scale')
        error.stage_detail='scale_analysis'
        error.scale=200
        error.cause=str(error)
        record=_abstention_record(
            method='sled',stage='generate',row={'image_id':'case-1','dataset':'ISIC'},
            error=error,elapsed_seconds=1.25)

        self.assertEqual(record,{
            'image_id':'case-1','dataset':'ISIC','method':'sled','source':None,
            'source_role':None,'stage':'generate','stage_detail':'scale_analysis',
            'reason':'No between-class contrast at this scale','elapsed_seconds':1.25,
            'audit':{'scale':200,'cause':'No between-class contrast at this scale'},
            'status':'abstained'})

    def test_abstention_record_preserves_known_rpi_encoder_source(self):
        from dermssl.segmentation_methods.common.inference import _abstention_record
        from dermssl.segmentation_methods.rpi_net.seeds import RPISourceDegenerateCase

        error=RPISourceDegenerateCase('Constant SSL feature grid','mocov2','P3')
        record=_abstention_record(
            method='rpi_net',stage='generate',row={'image_id':'case-2','dataset':'HAM10000'},
            error=error,elapsed_seconds=2.0)

        self.assertEqual(record['method'],'rpi_net')
        self.assertEqual(record['source'],'mocov2')
        self.assertEqual(record['source_role'],'P3')
        self.assertEqual(record['stage'],'generate')
        self.assertEqual(record['reason'],'Constant SSL feature grid')
        self.assertEqual(record['image_id'],'case-2')

    def test_abstention_coverage_retains_original_per_dataset_denominators(self):
        from dermssl.segmentation_methods.common.inference import _abstention_coverage

        rows=[{'dataset':'HAM10000'} for _ in range(2)]+[{'dataset':'ISIC2019'}]
        abstentions=[{'dataset':'HAM10000'}]
        coverage=_abstention_coverage(rows,abstentions)

        self.assertEqual(coverage['overall'],{'count':1,'denominator':3,'fraction':1/3})
        self.assertEqual(coverage['by_dataset']['HAM10000'],
                         {'count':1,'denominator':2,'fraction':0.5})
        self.assertEqual(coverage['by_dataset']['ISIC2019'],
                         {'count':0,'denominator':1,'fraction':0.0})
    def reviewed_gate_fixture(self, *, stage='generate', gate_id='gate_01_generate',
                              config_stages=None):
        from dermssl.segmentation_methods.common.training import _json_hash
        repo_root=Path(__file__).resolve().parents[2]
        fixture_dir=Path(tempfile.mkdtemp(prefix='.gate-review-test-',dir=repo_root))
        reserved=[{'image_id':'reserved-image','image_sha256':'e'*64}]
        evidence={}
        for check in ('exclusions_verified','duplicates_adjudicated','mask_content_validated',
                      'exposure_review_complete','evaluation_masks_isolated'):
            evidence_path=fixture_dir/f'{check}.json'
            evidence_path.write_text(json.dumps({'check':check,'verified':True,
                'review_revision':'protocol-review-v1','evaluation_cohort_sha256':
                __import__('hashlib').sha256(json.dumps(sorted((r['image_id'],r['image_sha256'])
                    for r in reserved),separators=(',',':')).encode()).hexdigest(),
                'reference_cohort_sha256':'f'*64,'learning_cohort_sha256s':['a'*64]}))
            evidence[check]={'path':str(evidence_path),'sha256':digest(evidence_path)}
        protocol_doc={'schema_version':1,'regime':'retrospective_public_benchmark',
            'protocol_id':'protocol-test-v1','review_revision':'protocol-review-v1',
            'accepted_by':'test','accepted_at':'2026-10-18',
            'patient_independence_accredited':False,'expert_masks_used_for_learning':False,
            'diagnoses_used_for_learning':False,'evaluation_cohort_sha256':
                __import__('hashlib').sha256(json.dumps(sorted((r['image_id'],r['image_sha256'])
                    for r in reserved),separators=(',',':')).encode()).hexdigest(),
            'reference_cohort_sha256':'f'*64,'reserved_images':reserved,
            'learning_cohort_sha256s':['a'*64],'prediction_threshold':.5,
            'threshold_inclusive':True,'bootstrap_unit':'image','bootstrap_seed':42,
            'bootstrap_replicates':100,'evidence':evidence}
        protocol_path=fixture_dir/'protocol.json'
        protocol_path.write_text(json.dumps(protocol_doc))
        protocol={'path':str(protocol_path),'sha256':digest(protocol_path),
                  'protocol_id':'protocol-test-v1'}
        self.doc['evaluation_protocol']=protocol;self.write()
        config={'resolution':8,'device':'cpu','execution_enabled':True,
                'evaluation_protocol':protocol,'stages':config_stages or [stage]}
        config_rel=f'{fixture_dir.relative_to(repo_root).as_posix()}/config.json'
        config_path=repo_root/config_rel
        config_path.write_text(json.dumps(config))
        predicates={'gate_bound':True,'execution_enabled':True,'data_verified':True,
                    'independent_anatomical_evaluation_resolved':True,
                    'resource_budget_measured':True,'weights_provenance_verified':True,
                    'smoke_passed':True,'patient_independence_accredited':False,
                    'retrospective_protocol_reviewed':True}
        gate={'schema_version':1,'method':'rpi_net','stage':stage,'gate_id':gate_id,
              'execution_enabled':True,'gate_bound':True,**{k:v for k,v in predicates.items() if k not in {'gate_bound','execution_enabled'}},
              'input_manifest_path':str(self.path),'input_manifest_sha256':digest(self.path),
              'config_path':config_rel,'config_sha256':_json_hash(config),
              'evaluation_protocol':protocol,'verification_revision':'review-test-v1'}
        receipt={'schema_version':1,'review_id':'review-test-v1',
                 'review_id_kind':'stable_evidence_review_id_not_a_git_commit','method':'rpi_net',
                 'protocol_acceptance':{'protocol_path':protocol['path'],
                                        'protocol_sha256':protocol['sha256'],
                                        'protocol_id':protocol['protocol_id']},
                 'input_manifests':{'learning':{'path':str(self.path),
                                                'sha256':digest(self.path)}},
                 'configuration_bindings':{gate_id:{'path':config_rel,
                                                    'canonical_sha256':_json_hash(config)}},
                 'supported_predicates':{gate_id:{k:v for k,v in predicates.items()
                                                    if k!='patient_independence_accredited'}},
                 'remaining_false_predicates':{gate_id:['patient_independence_accredited']}}
        receipt_path=fixture_dir/'receipt.json'
        receipt_path.write_text(json.dumps(receipt))
        gate['gate_review_receipt']={'path':receipt_path.relative_to(repo_root).as_posix(),
                                     'sha256':digest(receipt_path)}
        gate_path=self.root/'reviewed-gate.json'
        gate_path.write_text(json.dumps(gate))
        return gate_path,gate,receipt,receipt_path,config,fixture_dir

    def remove_reviewed_gate_fixture(self, fixture_dir):
        import shutil
        shutil.rmtree(fixture_dir)
    def test_original_and_pseudo_hashes_and_aligned_geometry(self):
        document=read_manifest(self.path,need_pseudos=True,training=True)
        dataset=make_dataset(document,size=8,paired_flip=True)
        for epoch in range(3):
            dataset.set_epoch(epoch);item=dataset[0]
            torch.testing.assert_close(item['image'][0],item['target'][0])
    def test_resnet50_parameter_count_and_stage_geometry(self):
        from dermssl.segmentation_methods.common.networks import ResNet50Stages
        model=ResNet50Stages(last_stride=1).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()),23508032)
        with torch.no_grad():stages=model(torch.rand(1,3,64,64))
        self.assertEqual(tuple(t.shape[1] for t in stages),(256,512,1024,2048))
        self.assertEqual(tuple(t.shape[-1] for t in stages),(16,8,4,4))
    def test_local_review_overlay_checks_geometry_and_stays_local(self):
        from dermssl.segmentation_methods.common.review import save_review
        directory=self.root/'review';directory.mkdir()
        save_review(np.zeros((3,8,8)),np.ones((1,8,8)),np.ones((8,8)),directory)
        self.assertTrue((directory/'overlay_0.png').is_file())
        self.assertFalse(json.loads((directory/'legend.json').read_text())['upload_to_wandb'])
        with self.assertRaises(ValueError):save_review(np.zeros((3,8,8)),np.ones((1,7,7)),np.ones((8,8)),directory)
    def test_mutated_original_is_rejected(self):
        Path(self.rows[0]['image_path']).write_bytes(b'changed')
        with self.assertRaises(ValueError):read_manifest(self.path)
    def test_corrupt_matching_image_uses_deterministic_invalid_placeholder(self):
        corrupt=self.root/'corrupt.jpg';corrupt.write_bytes(b'not a decodable image')
        row={'image_id':'corrupt-1','image_path':str(corrupt),'image_sha256':digest(corrupt)}
        from dermssl.segmentation_methods.common import data
        loader=getattr(data,'load_rgb_tensor_array',None)
        self.assertTrue(callable(loader),'shared loader must return image data and decode validity')
        rgb,image_valid=loader(row,8)
        self.assertFalse(image_valid)
        self.assertEqual(rgb.shape,(3,8,8))
        self.assertTrue(np.array_equal(rgb,np.zeros((3,8,8),dtype=np.float32)))
    def test_corrupt_matching_image_has_zero_dataset_validity(self):
        corrupt=self.root/'corrupt.jpg';corrupt.write_bytes(b'not a decodable image')
        pseudo=self.root/'corrupt.npy';np.save(pseudo,np.ones((8,8),dtype=np.float32))
        row={'image_id':'corrupt-1','dataset':'synthetic','image_path':str(corrupt),
             'image_sha256':digest(corrupt),'pseudo_paths':[str(pseudo)],
             'pseudo_sha256s':[digest(pseudo)],'pseudo_provenance':[self.rows[0]['pseudo_provenance'][0]]}
        document={**self.doc,'count':1,'records':[row]}
        item=make_dataset(document,size=8)[0]
        self.assertEqual(float(item['valid'].sum()),0.)
        self.assertEqual(float(item['image'].sum()),0.)
    def test_corrupt_image_does_not_relax_frozen_sha256(self):
        corrupt=self.root/'corrupt.jpg';corrupt.write_bytes(b'not a decodable image')
        row={'image_id':'corrupt-1','image_path':str(corrupt),'image_sha256':'0'*64}
        with self.assertRaisesRegex(ValueError,'Original changed during run'):
            rgb_tensor_array(row,8)
    def test_rgb_decode_restores_strict_pillow_mode_for_truncated_mask(self):
        from dermssl.segmentation_methods.common import data
        encoded=self.root/'encoded.jpg'
        Image.fromarray(np.random.default_rng(42).integers(0,256,(32,32,3),dtype=np.uint8)).save(encoded)
        truncated=self.root/'truncated.jpg';truncated.write_bytes(encoded.read_bytes()[:-2])
        mask=self.root/'truncated-mask.jpg';mask.write_bytes(truncated.read_bytes())
        previous=ImageFile.LOAD_TRUNCATED_IMAGES
        try:
            ImageFile.LOAD_TRUNCATED_IMAGES=False
            row={'image_id':'truncated-rgb','image_path':str(truncated),'image_sha256':digest(truncated)}
            rgb,image_valid=data.load_rgb_tensor_array(row,8)
            self.assertTrue(image_valid)
            self.assertEqual(rgb.shape,(3,8,8))
            self.assertFalse(ImageFile.LOAD_TRUNCATED_IMAGES)
            strict_decode=getattr(data,'strict_pillow_decode',None)
            self.assertTrue(callable(strict_decode),'evaluation needs a serialized strict Pillow decode guard')
            worker_started=threading.Event();rgb_open_attempted=threading.Event();worker_result=[]
            original_open=Image.open
            def monitored_open(path,*args,**kwargs):
                if Path(path)==truncated:rgb_open_attempted.set()
                return original_open(path,*args,**kwargs)
            def decode_rgb():
                worker_started.set()
                worker_result.append(data.load_rgb_tensor_array(row,8))
            with patch('PIL.Image.open',side_effect=monitored_open):
                with strict_decode():
                    worker=threading.Thread(target=decode_rgb)
                    worker.start()
                    self.assertTrue(worker_started.wait(1))
                    self.assertFalse(rgb_open_attempted.wait(.1))
                    with original_open(mask) as expert_mask:
                        with self.assertRaises(OSError):expert_mask.load()
                worker.join(timeout=2)
            self.assertFalse(worker.is_alive())
            self.assertTrue(worker_result[0][1])
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES=previous
    def test_test_partition_and_diagnoses_rejected(self):
        self.doc['partition']='target_test';self.write()
        with self.assertRaises(ValueError):read_manifest(self.path)
        self.doc['partition']='train';self.rows[0]['diagnosis']='forbidden';self.write()
        with self.assertRaises(ValueError):read_manifest(self.path)
    def test_expert_pseudo_and_empty_validity_rejected(self):
        self.rows[0]['pseudo_provenance'][0]['uses_expert_masks']=True;self.write()
        with self.assertRaises(ValueError):read_manifest(self.path,need_pseudos=True)
        with self.assertRaises(ValueError):masked_bce(torch.zeros(1,1,2,2),torch.ones(1,1,2,2),torch.zeros(1,1,2,2))
    def test_no_fixed_100_image_limit(self):
        records=[]
        for i in range(121):
            path=self.root/f'pool{i}.png';Image.fromarray(np.full((2,2,3),i,np.uint8)).save(path)
            records.append({'image_id':str(i),'dataset':'synthetic','image_path':str(path),'image_sha256':digest(path)})
        self.doc['records']=records;self.doc['count']=121;self.write()
        self.assertEqual(read_manifest(self.path)['count'],121)
    def test_source_normalization_is_identical_for_shallow_and_deep(self):
        from dermssl.segmentation_methods.common.bank import NormalizedEncoder
        class Identity(nn.Module):
            def forward(self,x):return x
            def shallow_features(self,x):return x
        model=NormalizedEncoder(Identity());x=torch.rand(1,3,8,8)
        torch.testing.assert_close(model(x),model.shallow_features(x))
        torch.testing.assert_close(model(x),(x-model.mean)/model.std)
    def test_cuda_cannot_start_without_a_measured_budget(self):
        from dermssl.segmentation_methods.common.training import prepare_device
        with patch('torch.cuda.is_available',return_value=True):
            with self.assertRaises(ValueError):prepare_device({'device':'cuda','resources':{}})
    def test_training_gate_cannot_be_satisfied_by_reading_a_paper(self):
        gate=self.root/'gate.json';gate.write_text(json.dumps({'method':'usl_net','input_manifest_sha256':digest(self.path),'verification_revision':'a'*40,'data_verified':True}))
        with self.assertRaises(ValueError):gate_report(gate,'usl_net',self.path)
    def test_rpi_gate_requires_all_binding_and_execution_flags(self):
        gate_path,gate,receipt,receipt_path,config,fixture_dir=self.reviewed_gate_fixture()
        try:
            for field,value in (('gate_bound',False),('execution_enabled',False)):
                original=gate[field];gate[field]=value;gate_path.write_text(json.dumps(gate))
                with self.subTest(field=field),self.assertRaises(ValueError):
                    gate_report(gate_path,'rpi_net',self.path,config=config,stage='generate')
                gate[field]=original
            config['execution_enabled']=False;gate_path.write_text(json.dumps(gate))
            with self.assertRaises(ValueError):
                gate_report(gate_path,'rpi_net',self.path,config=config,stage='generate')
            config['execution_enabled']=True
            gate_path.write_text(json.dumps(gate))
            self.assertEqual(gate_report(gate_path,'rpi_net',self.path,config=config,stage='generate'),gate)
        finally:self.remove_reviewed_gate_fixture(fixture_dir)
    def test_rpi_gate_rejects_missing_or_tampered_review_receipt(self):
        gate_path,gate,receipt,receipt_path,config,fixture_dir=self.reviewed_gate_fixture()
        try:
            original=gate.pop('gate_review_receipt');gate_path.write_text(json.dumps(gate))
            with self.assertRaises(ValueError):gate_report(gate_path,'rpi_net',self.path,config=config,stage='generate')
            gate['gate_review_receipt']=original;receipt_path.write_text(json.dumps({**receipt,'review_id':'tampered'}))
            gate_path.write_text(json.dumps(gate))
            with self.assertRaises(ValueError):gate_report(gate_path,'rpi_net',self.path,config=config,stage='generate')
        finally:self.remove_reviewed_gate_fixture(fixture_dir)
    def test_rpi_gate_rejects_review_identity_mismatches(self):
        gate_path,gate,receipt,receipt_path,config,fixture_dir=self.reviewed_gate_fixture()
        try:
            cases=(('stage','predict','generate'),('method','usl_net','generate'),
                   ('gate_id','gate_06_predict_evaluation','generate'),
                   ('verification_revision','other-review','generate'))
            for field,value,stage in cases:
                original=gate[field];gate[field]=value;gate_path.write_text(json.dumps(gate))
                with self.subTest(field=field),self.assertRaises(ValueError):
                    gate_report(gate_path,'rpi_net',self.path,config=config,stage=stage)
                gate[field]=original
            gate_path.write_text(json.dumps(gate))
            receipt_path.write_text(json.dumps({**receipt,'review_id_kind':''}))
            gate['gate_review_receipt']['sha256']=digest(receipt_path);gate_path.write_text(json.dumps(gate))
            with self.assertRaises(ValueError):gate_report(gate_path,'rpi_net',self.path,config=config,stage='generate')
            receipt_path.write_text(json.dumps({**receipt,'method':'usl_net'}))
            gate['gate_review_receipt']['sha256']=digest(receipt_path);gate_path.write_text(json.dumps(gate))
            with self.assertRaises(ValueError):gate_report(gate_path,'rpi_net',self.path,config=config,stage='generate')
        finally:self.remove_reviewed_gate_fixture(fixture_dir)
    def test_rpi_gate_stage_must_be_enabled_by_its_configuration(self):
        gate_path,gate,receipt,receipt_path,config,fixture_dir=self.reviewed_gate_fixture(
            stage='generate',config_stages=['fit'])
        try:
            self.assertEqual(gate['stage'],'generate')
            self.assertEqual(config['stages'],['fit'])
            with self.assertRaisesRegex(ValueError,'stage is not enabled by its configuration'):
                gate_report(gate_path,'rpi_net',self.path,config=config,stage='generate')
        finally:self.remove_reviewed_gate_fixture(fixture_dir)
    def test_rpi_gate_binds_manifest_configuration_and_protocol(self):
        gate_path,gate,receipt,receipt_path,config,fixture_dir=self.reviewed_gate_fixture()
        try:
            for field,value in (('input_manifest_path','different.manifest.json'),
                                ('input_manifest_sha256','0'*64),('config_path','different.json'),
                                ('config_sha256','1'*64)):
                original=gate[field];gate[field]=value;gate_path.write_text(json.dumps(gate))
                with self.subTest(field=field),self.assertRaises(ValueError):
                    gate_report(gate_path,'rpi_net',self.path,config=config,stage='generate')
                gate[field]=original
            protocol=gate['evaluation_protocol'];gate['evaluation_protocol']={**protocol,'protocol_id':'wrong'}
            gate_path.write_text(json.dumps(gate))
            with self.assertRaises(ValueError):gate_report(gate_path,'rpi_net',self.path,config=config,stage='generate')
            gate['evaluation_protocol']=protocol
            receipt['protocol_acceptance']={**receipt['protocol_acceptance'],'protocol_id':'wrong'}
            receipt_path.write_text(json.dumps(receipt))
            gate['gate_review_receipt']['sha256']=digest(receipt_path);gate_path.write_text(json.dumps(gate))
            with self.assertRaises(ValueError):gate_report(gate_path,'rpi_net',self.path,config=config,stage='generate')
        finally:self.remove_reviewed_gate_fixture(fixture_dir)
    def test_rpi_gate_rejects_unsupported_predicates_and_unaccounted_flags(self):
        gate_path,gate,receipt,receipt_path,config,fixture_dir=self.reviewed_gate_fixture()
        try:
            gate['resource_budget_measured']=False
            gate_path.write_text(json.dumps(gate))
            with self.assertRaises(ValueError):gate_report(gate_path,'rpi_net',self.path,config=config,stage='generate')
            gate['resource_budget_measured']=True;gate['invented_evidence']=True
            gate_path.write_text(json.dumps(gate))
            with self.assertRaises(ValueError):gate_report(gate_path,'rpi_net',self.path,config=config,stage='generate')
            del gate['invented_evidence'];gate['patient_independence_accredited']=True
            gate_path.write_text(json.dumps(gate))
            with self.assertRaises(ValueError):gate_report(gate_path,'rpi_net',self.path,config=config,stage='generate')
            gate['patient_independence_accredited']=False;del gate['smoke_passed']
            gate_path.write_text(json.dumps(gate))
            with self.assertRaises(ValueError):gate_report(gate_path,'rpi_net',self.path,config=config,stage='generate')
        finally:self.remove_reviewed_gate_fixture(fixture_dir)
    def test_rpi_gate_receipt_path_is_repository_root_relative(self):
        gate_path,gate,receipt,receipt_path,config,fixture_dir=self.reviewed_gate_fixture()
        previous=Path.cwd()
        try:
            unrelated=self.root/'unrelated';unrelated.mkdir();os.chdir(unrelated)
            self.assertEqual(gate_report(gate_path,'rpi_net',self.path,config=config,stage='generate'),gate)
        finally:
            os.chdir(previous);self.remove_reviewed_gate_fixture(fixture_dir)
    def test_current_rpi_draft_gates_remain_blocked(self):
        repo_root=Path(__file__).resolve().parents[2]
        gate_dir=repo_root/'plan-segmentacion/metodos-v8/launch-preparation/gates'
        config_dir=repo_root/'plan-segmentacion/metodos-v8/launch-preparation/configs'
        cases=(('rpi_01_generate.gate.draft.json','rpi_generate.draft.json','generate'),
               ('rpi_06_predict_evaluation.gate.draft.json',
                'rpi_predict_evaluation.draft.json','predict'))
        for gate_name,config_name,stage in cases:
            gate=json.loads((gate_dir/gate_name).read_text())
            config=json.loads((config_dir/config_name).read_text())
            self.assertIs(gate['gate_bound'],False)
            self.assertIs(gate['execution_enabled'],False)
            self.assertIs(gate['resource_budget_measured'],False)
            self.assertIs(config['execution_enabled'],False)
            with self.subTest(gate=gate_name),self.assertRaisesRegex(
                    ValueError,'Gate stage, binding, and execution authorization'):
                gate_report(gate_dir/gate_name,'rpi_net',self.path,config=config,stage=stage)
    def test_ccam_stabilized_waiver_still_only_covers_resource_and_smoke(self):
        waiver={'scope':{'method':'usl_net','stage':'ccam','variant':'ccam_stabilized_v1'},
                'waived_checks':['resource_budget_measured','smoke_passed'],
                'authorization_note':'Synthetic regression fixture'}
        config={'execution_enabled':True,'ccam_variant':'ccam_stabilized_v1',
                'admission_waiver':waiver}
        gate={'method':'usl_ccam','stage':'ccam','gate_bound':True,'execution_enabled':True,
              'input_manifest_sha256':digest(self.path),'verification_revision':'review-v1',
              'data_verified':True,'independent_anatomical_evaluation_resolved':True,
              'resource_budget_measured':False,'weights_provenance_verified':True,
              'smoke_passed':False,'admission_waiver':waiver}
        gate_path=self.root/'ccam-gate.json';gate_path.write_text(json.dumps(gate))
        self.assertEqual(gate_report(gate_path,'usl_ccam',self.path,config=config,stage='ccam'),gate)
    def test_weights_only_checkpoint_roundtrip_and_provenance(self):
        model=nn.Linear(2,1);path=self.root/'weights.pt'
        save_checkpoint(model,path,method='synthetic',revision='a'*40,manifest_sha=digest(self.path))
        restored=nn.Linear(2,1);load_reviewed(restored,path,path.with_suffix('.pt.json'),expected_method='synthetic')
        torch.testing.assert_close(model.weight,restored.weight)
        with self.assertRaises(ValueError):save_checkpoint(model,path,method='synthetic',revision='a'*40,manifest_sha=digest(self.path))
    def test_one_synthetic_epoch_skips_corrupt_images_before_loss(self):
        class Mini(nn.Module):
            def __init__(self):super().__init__();self.conv=nn.Conv2d(3,1,1)
            def forward(self,x):return {'logits':self.conv(x)}
            @staticmethod
            def loss(output,target,valid):return masked_bce(output['logits'],target,valid)
        Path(self.rows[0]['image_path']).write_bytes(b'corrupt but hash-matching')
        self.rows[0]['image_sha256']=digest(self.rows[0]['image_path']);self.write()
        gate=self.root/'gate.json';gate.write_text(json.dumps({'method':'usl_net','stage':'fit',
            'gate_bound':True,'execution_enabled':True,'input_manifest_sha256':digest(self.path),
            'verification_revision':'a'*40,**{key:True for key in ('data_verified','independent_anatomical_evaluation_resolved','resource_budget_measured','weights_provenance_verified','smoke_passed')}}))
        with patch('dermssl.segmentation_methods.common.training.model_for',return_value=Mini()):
            result=fit('usl_net',self.path,self.root/'run',{'epochs':1,'batch_size':2,'resolution':8,'device':'cpu','execution_enabled':True},gate,revision='a'*40)
        self.assertEqual(result[0]['sample_count'],2)
        self.assertEqual(result[0]['samples_observed'],2)
        self.assertEqual(result[0]['samples_used'],1)
        self.assertEqual(result[0]['samples_skipped_invalid'],1)
        self.assertTrue((self.root/'run/final.pt').is_file())
    def test_resume_restores_mid_epoch_sample_counters(self):
        from dermssl.segmentation_methods.common import training
        class Mini(nn.Module):
            def __init__(self):super().__init__();self.conv=nn.Conv2d(3,1,1)
            def forward(self,x):return {'logits':self.conv(x)}
            @staticmethod
            def loss(output,target,valid):return masked_bce(output['logits'],target,valid)
        Path(self.rows[1]['image_path']).write_bytes(b'corrupt but hash-matching')
        self.rows[1]['image_sha256']=digest(self.rows[1]['image_path']);self.write()
        gate=self.root/'resume-gate.json';gate.write_text(json.dumps({'method':'usl_net','stage':'fit',
            'gate_bound':True,'execution_enabled':True,'input_manifest_sha256':digest(self.path),
            'verification_revision':'a'*40,**{key:True for key in ('data_verified','independent_anatomical_evaluation_resolved','resource_budget_measured','weights_provenance_verified','smoke_passed')}}))
        config={'epochs':1,'batch_size':1,'resolution':8,'device':'cpu','seed':42,
                'checkpoint_every_steps':1,'execution_enabled':True}
        optimizer_step=torch.optim.AdamW.step
        def stop_after_step(optimizer,*args,**kwargs):
            result=optimizer_step(optimizer,*args,**kwargs);training.request_stop();return result
        with patch('dermssl.segmentation_methods.common.training.model_for',side_effect=lambda method:Mini()), \
             patch.object(torch.optim.AdamW,'step',new=stop_after_step):
            with self.assertRaises(InterruptedError):
                fit('usl_net',self.path,self.root/'resume-run',config,gate,revision='a'*40)
        with patch('dermssl.segmentation_methods.common.training.model_for',side_effect=lambda method:Mini()):
            result=fit('usl_net',self.path,self.root/'resume-run',config,gate,revision='a'*40,resume=True)
        self.assertEqual(result[0]['sample_count'],2)
        self.assertEqual(result[0]['samples_observed'],2)
        self.assertEqual(result[0]['samples_used'],1)
        self.assertEqual(result[0]['samples_skipped_invalid'],1)
    def test_invalid_frozen_image_blocks_export_with_id_and_no_pseudo_label(self):
        from dermssl.segmentation_methods.common.inference import export
        corrupt=self.root/'invalid.png';corrupt.write_bytes(b'corrupt but hash-matching')
        row={**self.rows[0],'image_path':str(corrupt),'image_sha256':digest(corrupt)}
        self.doc['records']=[row];self.doc['count']=1;self.write()
        out=self.root/'export';gate=self.root/'gate.json';gate.write_text('{}')
        with patch('dermssl.segmentation_methods.common.inference.gate_report'):
            with self.assertRaisesRegex(ValueError,'Invalid frozen images blocked complete export.*0'):
                export('sled','generate',self.path,out,{'resolution':8},gate,revision='a'*40)
        summary=json.loads((out/'summary.json').read_text())
        case=json.loads((out/'cases.jsonl').read_text())
        self.assertFalse(summary['export_complete'])
        self.assertEqual(summary['invalid_image_count'],1)
        self.assertEqual(summary['invalid_image_ids'],['0'])
        self.assertEqual(case['status'],'invalid_image')
        self.assertEqual(case['image_path'],str(corrupt))
        self.assertFalse(list((out/'case_000000').glob('pseudo_*.npy')))

    def test_hair_removal_preprocessing_cleans_dark_lines(self):
        import cv2
        from PIL import Image
        from dermssl.segmentation_methods.common.data import load_rgb_tensor_array
        img = np.full((224, 224, 3), (200, 150, 130), dtype=np.uint8)
        cv2.line(img, (10, 20), (200, 180), (10, 10, 10), 2)
        path = self.root / 'hairy_test.png'
        Image.fromarray(img).save(path)
        row = {'image_id': 'hairy_1', 'dataset': 'fixture', 'image_path': str(path), 'image_sha256': digest(path)}
        raw_rgb, valid_raw = load_rgb_tensor_array(row, 224, hair_removal=False)
        clean_rgb, valid_clean = load_rgb_tensor_array(row, 224, hair_removal=True)
        self.assertTrue(valid_raw and valid_clean)
        # Raw has dark pixels (< 0.1) from the black hair line
        self.assertTrue((raw_rgb < 0.1).any())
        # Clean has the hair inpainted with skin tone; min value is much higher
        self.assertGreater(clean_rgb.min(), 0.3)


if __name__=='__main__':unittest.main()
