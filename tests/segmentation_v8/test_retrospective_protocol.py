"""Contract fixtures for UNABIA only; no real images or model execution."""
import importlib.util
import json
from pathlib import Path
import tempfile
import sys
import unittest
import hashlib

import numpy as np
from PIL import Image

from dermssl.segmentation_methods.common.data import digest, read_manifest
from dermssl.segmentation_methods.common.protocol import cohort_digest, object_digest, validate_binding


class RetrospectiveFixture:
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        image = self.root / 'image.png'
        Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(image)
        self.rows = [{'image_id': 'ISIC_0000001', 'dataset': 'isic2018_task1',
                      'image_path': str(image), 'image_sha256': digest(image)}]
        self.protocol = {'schema_version': 1, 'protocol_id': 'fixture-r1',
                         'regime': 'retrospective_public_benchmark', 'review_revision': 'a'*40,
                         'accepted_by': 'fixture-reviewer', 'accepted_at': '2026-10-15',
                         'patient_independence_accredited': False,
                         'expert_masks_used_for_learning': False,
                         'diagnoses_used_for_learning': False,
                         'evaluation_cohort_sha256': cohort_digest(self.rows),
                         'reference_cohort_sha256': 'd'*64,
                         'reserved_images': [{k: self.rows[0][k] for k in ('image_id','image_sha256')}],
                         'learning_cohort_sha256s': ['e'*64],
                         'prediction_threshold': 0.5, 'threshold_inclusive': True,
                         'bootstrap_unit': 'image', 'bootstrap_seed': 42,
                         'bootstrap_replicates': 100, 'evidence': {}}
        for name in ('exclusions_verified', 'duplicates_adjudicated', 'mask_content_validated',
                     'exposure_review_complete', 'evaluation_masks_isolated'):
            path = self.root / (name + '.json')
            path.write_text(json.dumps({'check': name, 'verified': True,
                                        'review_revision': 'a'*40}))
            self.protocol['evidence'][name] = {'path': str(path), 'sha256': digest(path)}
        self.pin()
        self.doc = {'schema_version': 1, 'partition': 'evaluation', 'count': 1,
                    'evaluation_protocol': self.ref.copy(), 'records': self.rows,
                    'eligibility': {'verified': True, 'excludes_target_test': True,
                                    'patient_lesion_groups_preserved': False,
                                    'patient_independence_accredited': False,
                                    'deduplication_preserved': True,
                                    'source_manifest_sha256': 'b'*64,
                                    'exclusions_sha256': 'c'*64,
                                    'verification_revision': 'a'*40}}
        self.manifest = self.root / 'manifest.json'
        self.write_manifest()

    def pin(self):
        for reference in self.protocol['evidence'].values():
            receipt=json.loads(Path(reference['path']).read_text())
            for key in ('evaluation_cohort_sha256','reference_cohort_sha256','learning_cohort_sha256s'):
                receipt[key]=self.protocol[key]
            Path(reference['path']).write_text(json.dumps(receipt))
            reference['sha256']=digest(reference['path'])
        path = self.root / 'protocol.json'
        path.write_text(json.dumps(self.protocol))
        self.ref = {'path': str(path), 'sha256': digest(path), 'protocol_id': 'fixture-r1'}

    def write_manifest(self):
        self.manifest.write_text(json.dumps(self.doc))


class RetrospectiveProtocol(RetrospectiveFixture, unittest.TestCase):
    def test_reserved_images_are_available_only_to_prediction(self):
        self.assertEqual(read_manifest(self.manifest, purpose='predict')['count'], 1)
        for purpose in ('fit', 'generate', 'ccam', 'refine', 'pretrain'):
            with self.subTest(purpose=purpose), self.assertRaises(ValueError):
                read_manifest(self.manifest, purpose=purpose)

    def test_pool_v2_selection_and_full_isic2018_protocol_must_bind_across_documents(self):
        contract = {
            'contract_id': 'classification_split_master_v2_isic2018_task1_2594',
            'source_receipt_sha256': '412b71ef4a46e87a2fe877567980bced5e7eb778142328e59eb9943daea2636d',
            'source_pool_manifest_sha256': '60775b56e0f636ebc2d861a20b429c2f01bc55e74232582f56c3ebdff5e480ee',
            'source_exclusions_sha256': '9cd28d5f0fa099afe14e58088d4cbe8776147bed60add6bbe1dfb422a54acccc',
            'selection_manifest_sha256': '222fb1eabe5813ce5e5de328d91cba6c6ee2225a36c552f83e96b61f4d627809',
            'selection_count': 34330,
            'selection_dataset_counts': {'ISIC2019': 14411, 'ISIC2020': 19919},
            'selection_cohort_sha256': '469c275f2a22bd21a2cf496f4a85701f53776adbaea21f07aac1827de69810c2',
            'evaluation_manifest_sha256': 'ba00754d280662656aaa58fe1647d963a6b660ee298c20be845c2505d146c787',
            'evaluation_pair_manifest_sha256': '53009a68073d6ae1048063a9328a6e7bc6b9ef34cdf0096d64ebaa866fe0f179',
            'evaluation_pair_receipt_sha256': '25f42c626ba6c4db8583b0220dcbd2f0450665fbbe3c62133741859988dc35a8',
            'evaluation_cohort_sha256': 'db9b966a492558b19687b7d473dae4ad4ceb73e7f2cc2e6d851dd6218c542d8b',
            'evaluation_reference_cohort_sha256': '4e21998933b6051f9e2240229052234b1d7857a6feba8ec7986412628a9ecb53',
            'evaluation_count': 2594,
            'base_protocol_id': 'v8_conservative_retrospective_20261016',
            'base_protocol_sha256': 'f4836405a7cbb8309f1757a3488e34ab4fa4f4f02f785b4f72bae79b9d349b03',
            'patient_independence_accredited': False,
        }
        self.protocol['learning_pool_contract'] = contract
        self.protocol['learning_cohort_sha256s'] = [contract['selection_cohort_sha256']]
        self.protocol['evaluation_count'] = 2594
        self.protocol['evaluation_manifest_sha256'] = contract['evaluation_manifest_sha256']
        manifest_path = (Path(__file__).resolve().parents[2]
                         / 'resultados/preparacion_v8/isic2018_eval_2594_20261022/manifest.json')
        full_pairs = json.loads(manifest_path.read_text(encoding='utf-8'))['records']
        self.protocol['reserved_images'] = [
            {'image_id': row['image_id'], 'image_sha256': row['image']['sha256']}
            for row in full_pairs
        ]
        self.protocol['evaluation_cohort_sha256'] = cohort_digest(self.protocol['reserved_images'])
        self.protocol['reference_cohort_sha256'] = object_digest(sorted(
            (row['image_id'], row['image']['sha256'], row['mask']['sha256'])
            for row in full_pairs
        ))
        self.assertEqual(self.protocol['evaluation_cohort_sha256'], contract['evaluation_cohort_sha256'])
        self.assertEqual(self.protocol['reference_cohort_sha256'], contract['evaluation_reference_cohort_sha256'])
        pair_receipt_path = (manifest_path.parent / 'manifest.receipt.json')
        self.protocol['evaluation_pair_receipt'] = {
            'path': str(pair_receipt_path), 'sha256': contract['evaluation_pair_receipt_sha256']}
        self.doc['records'] = self.protocol['reserved_images']
        self.doc['count'] = 2594
        self.doc['pool_contract'] = contract
        self.doc['eligibility']['patient_independence_accredited'] = False
        self.doc['eligibility']['patient_lesion_groups_preserved'] = False
        self.pin()
        self.doc['evaluation_protocol'] = self.ref.copy()
        self.write_manifest()
        config = {'evaluation_protocol': self.ref.copy(), 'pool_contract': contract}
        gate = {'evaluation_protocol': self.ref.copy(), 'pool_contract': contract}

        self.assertEqual(validate_binding(config, gate, self.doc), self.protocol)
        gate['pool_contract'] = {**contract, 'selection_count': 34784}
        with self.assertRaisesRegex(ValueError, 'pool-v2 contract'):
            validate_binding(config, gate, self.doc)

    def test_patient_claim_and_missing_adjudication_cannot_relax_gate(self):
        self.protocol['patient_independence_accredited'] = True
        self.pin()
        with self.assertRaises(ValueError):
            validate_binding({'evaluation_protocol': self.ref})
        self.protocol['patient_independence_accredited'] = False
        del self.protocol['evidence']['duplicates_adjudicated']
        self.pin()
        with self.assertRaises(ValueError):
            validate_binding({'evaluation_protocol': self.ref})

    def test_binding_rejects_different_config_and_tampered_evidence(self):
        other = dict(self.ref, protocol_id='different')
        with self.assertRaises(ValueError):
            validate_binding({'evaluation_protocol': self.ref}, {'evaluation_protocol': other})
        evidence = self.protocol['evidence']['exclusions_verified']['path']
        Path(evidence).write_text('{}')
        with self.assertRaises(ValueError):
            validate_binding({'evaluation_protocol': self.ref})

    def test_evaluation_rejects_pseudos_and_changed_cohort(self):
        self.rows[0]['pseudo_paths'] = []
        self.write_manifest()
        with self.assertRaises(ValueError):
            read_manifest(self.manifest, purpose='predict')
        del self.rows[0]['pseudo_paths']
        self.rows[0]['image_id'] = 'ISIC_0000002'
        self.write_manifest()
        with self.assertRaises(ValueError):
            read_manifest(self.manifest, purpose='predict')

    def test_training_cannot_relabel_reserved_images(self):
        self.doc['partition'] = 'train'
        self.write_manifest()
        with self.assertRaises(ValueError):
            read_manifest(self.manifest, purpose='fit', training=True)

    def test_refinement_direct_api_cannot_consume_evaluation(self):
        from dermssl.segmentation_methods.common.refinement import refined_manifest
        with self.assertRaises(ValueError):
            refined_manifest(self.doc, self.root/'missing', self.root/'refined', 'usl_net', 'a'*40)


class FrozenExportEvaluation(RetrospectiveFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        script = Path(__file__).resolve().parents[2] / 'scripts/evaluate_segmentation_v8.py'
        spec = importlib.util.spec_from_file_location('v8_eval_contract', script)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    def test_threshold_tie_is_foreground_and_empty_metric_is_null(self):
        result = self.module.score_probability(np.array([[0.5, 0.49]]), np.array([[1, 0]]))
        self.assertEqual(result['dice'], 1.0)
        self.assertEqual(result['iou'], 1.0)
        calibrated = self.module.score_probability(np.array([[0.3, 0.29]]), np.array([[1, 0]]), threshold=0.3)
        self.assertEqual(calibrated['dice'], 1.0)
        empty = self.module.score_probability(np.zeros((1, 2)), np.zeros((1, 2)))
        self.assertIsNone(empty['sensitivity'])
        json.dumps(empty, allow_nan=False)

    def test_id_matching_rejects_duplicates_extras_and_missing(self):
        for rows in ([{'image_id': 'a'}, {'image_id': 'a'}], [{'image_id': 'b'}], []):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.module.exact_index(rows, {'a'})

    def test_failed_cases_keep_original_denominator(self):
        result = self.module.summarize_cases([
            {'image_id': 'a', 'status': 'ok', 'dice': 1., 'iou': 1., 'sensitivity': None},
            {'image_id': 'b', 'status': 'abstained', 'dice': 0., 'iou': 0., 'sensitivity': None},
        ], replicates=100, seed=42)
        self.assertEqual(result['denominator'], 2)
        self.assertEqual(result['failed_count'], 1)
        self.assertEqual(result['metrics']['dice']['mean'], .5)
        self.assertEqual(result['metrics']['sensitivity']['undefined_count'], 2)
        self.assertIsNone(result['metrics']['sensitivity']['mean'])
        self.assertEqual(result['bootstrap_unit'], 'image')
        json.dumps(result, allow_nan=False)

    def test_complete_export_scores_and_tampered_probability_aborts(self):
        from dermssl.segmentation_methods.common.protocol import object_digest
        mask=self.root/'mask.png'
        Image.fromarray(np.full((2,2),255,np.uint8)).save(mask)
        self.protocol['reference_cohort_sha256']=object_digest([
            ('ISIC_0000001',self.rows[0]['image_sha256'],digest(mask))])
        self.pin();self.doc['evaluation_protocol']=self.ref.copy();self.write_manifest()
        refs={'schema_version':1,'partition':'evaluation','evaluation_protocol':self.ref.copy(),
              'evaluation_cohort_sha256':self.protocol['evaluation_cohort_sha256'],'count':1,
              'records':[dict(image_id='ISIC_0000001',image_sha256=self.rows[0]['image_sha256'],
                              mask_path=str(mask),mask_sha256=digest(mask))]}
        reference=self.root/'references.json';reference.write_text(json.dumps(refs))
        export=self.root/'export';export.mkdir()
        config={'evaluation_protocol':self.ref.copy(),'resolution':2,
                'execution_enabled':True,'stages':['predict']}
        (export/'config.json').write_text(json.dumps(config))
        gate={'method':'sled','stage':'predict','gate_bound':True,'execution_enabled':True,
              'input_manifest_sha256':digest(self.manifest),
              'evaluation_protocol':self.ref.copy(),'config_sha256':object_digest(config),
              'patient_independence_accredited':False,'retrospective_protocol_reviewed':True,
              'verification_revision':'a'*40,**{k:True for k in (
                  'data_verified','resource_budget_measured','weights_provenance_verified','smoke_passed')}}
        (export/'gate.json').write_text(json.dumps(gate))
        probability=export/'probability.npy';np.save(probability,np.full((2,2),.5))
        valid=export/'valid.npy';np.save(valid,np.ones((2,2)))
        case={'image_id':'ISIC_0000001','image_sha256':self.rows[0]['image_sha256'],
              'status':'ok','prediction_path':str(probability),'prediction_sha256':digest(probability),
              'valid_path':str(valid),'valid_sha256':digest(valid)}
        (export/'cases.jsonl').write_text(json.dumps(case)+'\n')
        summary={'stage':'predict','method':'sled','export_complete':True,'input_count':1,
                 'checkpoint_kind':'image_wise_no_checkpoint',
                 'successful_count':1,'abstentions':0,'input_manifest_sha256':digest(self.manifest),
                 'config_sha256':object_digest(config),'gate_sha256':digest(export/'gate.json'),
                 'cases_sha256':digest(export/'cases.jsonl'),'prediction_threshold':.5,
                 'threshold_inclusive':True,'evaluation_protocol':self.ref.copy()}
        (export/'summary.json').write_text(json.dumps(summary))
        report=self.module.evaluate_export(self.manifest,reference,export,code_revision='a'*40)
        self.assertEqual(report['metrics']['dice']['mean'],1.)
        self.assertFalse(report['patient_independence_accredited'])
        evaluator=Path(self.module.__file__)
        metrics=Path(self.module._metrics_module().__file__)
        self.assertEqual(report['evaluator_sha256'],hashlib.sha256(evaluator.read_bytes()).hexdigest())
        self.assertEqual(report['metrics_sha256'],hashlib.sha256(metrics.read_bytes()).hexdigest())
        eval_inputs=Path(self.module.ROOT/'plan-segmentacion/comun/evaluacion/eval_inputs.py')
        self.assertEqual(report['code_files']['plan-segmentacion/comun/evaluacion/eval_inputs.py'],
                         hashlib.sha256(eval_inputs.read_bytes()).hexdigest())
        self.assertEqual(report['code_revision'],'a'*40)
        np.save(probability,np.zeros((2,2)))
        with self.assertRaises(ValueError):
            self.module.evaluate_export(self.manifest,reference,export,code_revision='a'*40)

    def test_evaluator_requires_explicit_snapshot_revision(self):
        with self.assertRaises(ValueError):
            self.module.evaluate_export(self.manifest,self.root/'absent',self.root/'absent',code_revision=None)

    def test_evaluator_provenance_fails_clearly_when_eval_inputs_is_missing(self):
        original_root = self.module.ROOT
        try:
            self.module.ROOT = self.root
            with self.assertRaisesRegex(FileNotFoundError, 'eval_inputs.py'):
                self.module.evaluator_provenance('a'*40)
        finally:
            self.module.ROOT = original_root

    def test_neural_export_rejects_missing_or_substituted_lineage_receipt(self):
        import torch
        from dermssl.segmentation_methods.common.checkpoints import save_checkpoint
        path=self.root/'final.pt';model=torch.nn.Linear(1,1)
        lineage={'protocol_sha256':self.ref['sha256'],'training_manifest_sha256':'b'*64,
                 'training_gate_sha256':'c'*64,'training_cohort_sha256':'e'*64}
        save_checkpoint(model,path,method='usl_net',revision='a'*40,manifest_sha='b'*64,lineage=lineage)
        provenance=path.with_suffix('.pt.json')
        config={'evaluation_protocol':self.ref.copy(),'checkpoint':str(path),
                'checkpoint_provenance':str(provenance),'checkpoint_lineage':lineage,
                'checkpoint_sha256':digest(path),'checkpoint_provenance_sha256':digest(provenance),
                'execution_enabled':True,'stages':['predict']}
        with self.assertRaises(ValueError):
            self.module.verify_checkpoint_export(config,{},self.root,'usl_net')
        receipt={'method':'usl_net','checkpoint_sha256':digest(path),
                 'provenance_sha256':digest(provenance),'lineage':lineage,
                 'patient_independence_accredited':False}
        receipt_path=self.root/'checkpoint.lineage.json';receipt_path.write_text(json.dumps(receipt))
        summary={'checkpoint_kind':'trained','checkpoint_lineage_sha256':digest(receipt_path)}
        self.module.verify_checkpoint_export(config,summary,self.root,'usl_net')
        receipt['lineage']=dict(lineage,training_gate_sha256='f'*64)
        receipt_path.write_text(json.dumps(receipt))
        summary['checkpoint_lineage_sha256']=digest(receipt_path)
        with self.assertRaises(ValueError):
            self.module.verify_checkpoint_export(config,summary,self.root,'usl_net')

    def test_refinement_rejects_historical_export_and_inappropriate_checkpoint_kind(self):
        from dermssl.segmentation_methods.common.refinement import refined_manifest
        from dermssl.segmentation_methods.common.protocol import object_digest
        import torch
        from dermssl.segmentation_methods.common.checkpoints import save_checkpoint
        image=self.root/'learning.png';Image.fromarray(np.ones((2,2,3),np.uint8)).save(image)
        pseudo=self.root/'pseudo.npy';np.save(pseudo,np.zeros((2,2)))
        row={'image_id':'learning-1','dataset':'fixture','image_path':str(image),'image_sha256':digest(image),
             'pseudo_paths':[str(pseudo)],'pseudo_sha256s':[digest(pseudo)],
             'pseudo_provenance':[{'method':'usl_net','producer_revision':'a'*40,
                                   'uses_expert_masks':False,'uses_diagnoses':False}]}
        self.protocol['learning_cohort_sha256s']=[cohort_digest([row])];self.pin()
        self.doc.update(partition='train',records=[row],evaluation_protocol=self.ref.copy())
        self.write_manifest()
        weights=self.root/'trained.pt'
        lineage={'protocol_sha256':self.ref['sha256'],'training_manifest_sha256':digest(self.manifest),
                 'training_gate_sha256':'c'*64,'training_cohort_sha256':cohort_digest([row])}
        save_checkpoint(torch.nn.Linear(1,1),weights,method='usl_net',revision='a'*40,
                        manifest_sha=digest(self.manifest),lineage=lineage)
        sidecar=weights.with_suffix('.pt.json')
        config={'evaluation_protocol':self.ref.copy(),'checkpoint':str(weights),
                'checkpoint_provenance':str(sidecar),'checkpoint_lineage':lineage,
                'checkpoint_sha256':digest(weights),'checkpoint_provenance_sha256':digest(sidecar),
                'execution_enabled':True,'stages':['predict']}
        export=self.root/'prediction';export.mkdir();case_dir=export/'case_000000';case_dir.mkdir()
        probability=case_dir/'probability.npy';np.save(probability,np.zeros((2,2)))
        case={'image_id':'learning-1','image_sha256':digest(image),'status':'ok',
              'prediction_path':str(probability),'prediction_sha256':digest(probability)}
        (export/'cases.jsonl').write_text(json.dumps(case)+'\n')
        (export/'config.json').write_text(json.dumps(config))
        gate={'method':'usl_net','stage':'predict','gate_bound':True,'execution_enabled':True,
              'input_manifest_sha256':digest(self.manifest),
              'config_sha256':object_digest(config),'evaluation_protocol':self.ref.copy(),
              'patient_independence_accredited':False,'retrospective_protocol_reviewed':True,
              'verification_revision':'a'*40,**{k:True for k in (
                  'data_verified','resource_budget_measured','weights_provenance_verified','smoke_passed')}}
        (export/'gate.json').write_text(json.dumps(gate))
        receipt={'method':'usl_net','checkpoint_sha256':digest(weights),'provenance_sha256':digest(sidecar),
                 'lineage':lineage,'patient_independence_accredited':False}
        receipt_path=export/'checkpoint.lineage.json';receipt_path.write_text(json.dumps(receipt))
        summary={'method':'usl_net','stage':'predict','export_complete':True,'input_count':1,
                 'successful_count':1,'abstentions':0,'input_manifest_sha256':digest(self.manifest),
                 'input_cohort_sha256':cohort_digest([row]),'config_sha256':object_digest(config),
                 'gate_sha256':digest(export/'gate.json'),'cases_sha256':digest(export/'cases.jsonl'),
                 'evaluation_protocol':self.ref.copy(),'checkpoint_kind':'trained',
                 'checkpoint_lineage_sha256':digest(receipt_path)}
        from dermssl.segmentation_methods.common.checkpoints import verify_prediction_export
        (export/'summary.json').write_text(json.dumps(summary))
        accepted=verify_prediction_export(self.doc,self.manifest,export,'usl_net')
        self.assertEqual(accepted['input_manifest_sha256'],digest(self.manifest))
        for name in ('historical','wrong-kind','substituted-receipt'):
            changed=json.loads(json.dumps(summary))
            if name=='historical':del changed['evaluation_protocol']
            if name=='wrong-kind':changed['checkpoint_kind']='image_wise_no_checkpoint'
            if name=='substituted-receipt':
                receipt['lineage']=dict(lineage,training_gate_sha256='f'*64)
                receipt_path.write_text(json.dumps(receipt));changed['checkpoint_lineage_sha256']=digest(receipt_path)
            (export/'summary.json').write_text(json.dumps(changed))
            with self.subTest(name=name),self.assertRaises(ValueError):
                refined_manifest(self.doc,export,self.root/name,'usl_net','a'*40,manifest_path=self.manifest)


class CheckpointLineage(unittest.TestCase):
    def test_legacy_checkpoint_cannot_gain_lineage_by_substituting_sidecar(self):
        import torch
        from dermssl.segmentation_methods.common.checkpoints import save_checkpoint,load_reviewed
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'old.pt';model=torch.nn.Linear(1,1)
            save_checkpoint(model,path,method='usl_net',revision='a'*40,manifest_sha='b'*64)
            origin_path=path.with_suffix('.pt.json')
            origin=json.loads(origin_path.read_text())
            lineage={'protocol_sha256':'c'*64,'training_manifest_sha256':'b'*64,
                     'training_gate_sha256':'d'*64,'training_cohort_sha256':'e'*64}
            origin['lineage']=lineage;origin_path.write_text(json.dumps(origin))
            with self.assertRaises(ValueError):
                load_reviewed(model,path,origin_path,expected_method='usl_net',expected_lineage=lineage)

    def test_checkpoint_lineage_mismatch_aborts_before_loading_weights(self):
        import torch
        from dermssl.segmentation_methods.common.checkpoints import save_checkpoint,load_reviewed
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'new.pt';model=torch.nn.Linear(1,1)
            lineage={'protocol_sha256':'c'*64,'training_manifest_sha256':'b'*64,
                     'training_gate_sha256':'d'*64,'training_cohort_sha256':'e'*64}
            save_checkpoint(model,path,method='usl_net',revision='a'*40,manifest_sha='b'*64,lineage=lineage)
            changed=dict(lineage,training_gate_sha256='f'*64)
            with self.assertRaises(ValueError):
                load_reviewed(model,path,path.with_suffix('.pt.json'),expected_lineage=changed)
            loaded=load_reviewed(model,path,path.with_suffix('.pt.json'),expected_lineage=lineage)
            self.assertEqual(loaded['lineage']['training_gate_sha256'],'d'*64)
            self.assertFalse(loaded['patient_independence_accredited'])


class USLAutoChainContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        for name, path in (
            ('usl_auto_chain_contract', root/'scripts/run_usl_auto_chain_v8.py'),
            ('usl_post_ccam_prep_contract', root/'scripts/prepare_usl_post_ccam_stages_v8.py'),
        ):
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            setattr(cls, name, module)


    def test_run_root_and_epoch_budget_are_required_cli_arguments(self):
        parser = self.usl_auto_chain_contract.build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([])
        args = parser.parse_args(['--run-root', 'new-run', '--epochs-per-cycle', '20'])
        self.assertEqual(args.run_root, Path('new-run'))
        self.assertEqual(args.epochs_per_cycle, 20)

    def test_run_root_process_lock_rejects_concurrent_holder_and_releases(self):
        with tempfile.TemporaryDirectory() as directory:
            run_root = Path(directory)
            with self.usl_auto_chain_contract.run_root_process_lock(run_root):
                with self.assertRaisesRegex(RuntimeError, 'already active'):
                    with self.usl_auto_chain_contract.run_root_process_lock(run_root):
                        self.fail('A second auto-chain must not enter the same run root')
            with self.usl_auto_chain_contract.run_root_process_lock(run_root):
                self.assertTrue((run_root.parent/f'.{run_root.name}.auto_chain.lock').is_file())

    def test_concurrent_second_process_fails_without_creating_run_root(self):
        import subprocess
        import time
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            run_root = parent/'future-run'
            marker = parent/'lock-held'
            script_path = Path(self.usl_auto_chain_contract.__file__)
            code = (
                "import runpy,sys,time; from pathlib import Path; "
                "ns=runpy.run_path(sys.argv[1]); root=Path(sys.argv[2]); marker=Path(sys.argv[3]); "
                "lock=ns['run_root_process_lock']; "
                "ctx=lock(root); ctx.__enter__(); marker.write_text('held'); time.sleep(30)"
            )
            process = subprocess.Popen([sys.executable, '-c', code, str(script_path),
                                        str(run_root), str(marker)])
            try:
                deadline = time.monotonic()+10
                while time.monotonic() < deadline and not marker.exists() and process.poll() is None:
                    time.sleep(.05)
                self.assertTrue(marker.exists(), 'Lock-holding child process did not start')
                with self.assertRaisesRegex(RuntimeError, 'already active'):
                    with self.usl_auto_chain_contract.run_root_process_lock(run_root):
                        self.fail('Second process entered a run root held by another process')
                self.assertFalse(run_root.exists())
            finally:
                process.terminate()
                process.wait(timeout=10)

    def test_lock_refuses_missing_parent_without_creating_it(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_parent = Path(directory)/'missing-parent'
            run_root = missing_parent/'future-run'
            with self.assertRaisesRegex(FileNotFoundError, 'parent'):
                with self.usl_auto_chain_contract.run_root_process_lock(run_root):
                    self.fail('Locking must not create a missing parent')
            self.assertFalse(missing_parent.exists())

    def test_nonempty_run_root_requires_explicit_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            run_root = Path(directory)
            (run_root/'previous-run.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'resume'):
                self.usl_auto_chain_contract.validate_run_root(run_root, resume=False)
            self.assertEqual(self.usl_auto_chain_contract.validate_run_root(run_root, resume=True), run_root)

    def test_epoch_budget_is_bound_to_each_of_three_fit_stages(self):
        specs = self.usl_post_ccam_prep_contract.build_stage_specs(Path('run'), epochs_per_cycle=20)
        fit_stages = [spec for spec in specs.values() if spec['stage'] == 'fit']
        self.assertEqual(len(fit_stages), 3)
        self.assertEqual([spec['epochs'] for spec in fit_stages], [20, 20, 20])
        self.assertEqual(self.usl_post_ccam_prep_contract.USL_POLICY['low'], 0.35)
        self.assertEqual(self.usl_post_ccam_prep_contract.USL_POLICY['high'], 0.65)

    def test_preparation_gate_is_disabled_without_hashed_resource_and_smoke_receipts(self):
        gate = self.usl_post_ccam_prep_contract.build_draft_gate(
            '02_fit_cycle01', {'stage': 'fit'}, 'config.json', 'a'*64,
            'manifest.json', 'b'*64)
        for key in ('execution_enabled', 'execution_ready', 'gate_bound', 'resource_budget_measured',
                    'resource_caps_measured', 'smoke_passed', 'launch_ready', 'training_started'):
            self.assertIs(gate[key], False)

    def test_preparation_always_refuses_existing_package(self):
        guard = self.usl_post_ccam_prep_contract.guard_existing_stage_package
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = [root/'config.json', root/'gate.json', root/'plan.json']
            self.assertFalse(guard(package))
            package[1].write_text('{}')
            with self.assertRaisesRegex(ValueError, 'will not be overwritten'):
                guard(package)

    def test_execution_gate_requires_verified_hashed_resource_and_smoke_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {'method': 'usl_net', 'execution_enabled': True, 'stages': ['fit']}
            config_path = root/'config.json'
            config_path.write_text(json.dumps(config))
            manifest_path = root/'manifest.json'
            manifest_path.write_text('{}')
            manifest_sha = self.usl_auto_chain_contract.file_sha256(manifest_path)
            config_sha = self.usl_auto_chain_contract.object_sha256(config)
            common = {'schema_version': 1, 'receipt_complete': True,
                      'config_sha256': config_sha, 'manifest_sha256': manifest_sha}
            resource = dict(common, resource_budget_measured=True, resource_caps_measured=True)
            smoke = dict(common, smoke_passed=True)
            receipt_paths = {}
            for key, payload in (('resource_evidence', resource), ('smoke_evidence', smoke)):
                path = root/f'{key}.json'
                path.write_text(json.dumps(payload))
                receipt_paths[key] = {'path': str(path), 'sha256': self.usl_auto_chain_contract.file_sha256(path)}
            gate = {'method': 'usl_net', 'stage': 'fit', 'execution_enabled': True, 'gate_bound': True,
                    'launch_ready': True, 'resource_budget_measured': True,
                    'resource_caps_measured': True, 'smoke_passed': True,
                    'config_sha256': config_sha, 'input_manifest_sha256': manifest_sha,
                    'config_path': str(config_path), 'input_manifest_path': str(manifest_path),
                    **receipt_paths}
            gate_path = root/'gate.json'
            gate_path.write_text(json.dumps(gate))
            self.assertTrue(self.usl_auto_chain_contract.validate_execution_gate(
                gate_path, config_path, manifest_path, stage='fit'))
            gate.pop('resource_evidence')
            gate_path.write_text(json.dumps(gate))
            with self.assertRaisesRegex(ValueError, 'resource|receipt'):
                self.usl_auto_chain_contract.validate_execution_gate(
                    gate_path, config_path, manifest_path, stage='fit')

    def test_resume_requires_exact_run_identity_and_rejects_legacy_root(self):
        with tempfile.TemporaryDirectory() as directory:
            run_root = Path(directory)
            source_paths = {}
            for category, names in (('manifest', ('learning', 'evaluation', 'references', 'protocol')),
                                    ('asset', ('source_bank', 'ccam')),
                                    ('code', ('runner', 'evaluator'))):
                for name in names:
                    path = run_root/f'{category}-{name}.json'
                    path.write_text(f'{category}:{name}')
                    source_paths.setdefault(category, {})[name] = path
            identity = self.usl_auto_chain_contract.build_run_identity(
                epochs_per_cycle=20, device='cuda:1', batch_size=16, num_workers=0,
                manifest_paths=source_paths['manifest'], asset_paths=source_paths['asset'],
                code_paths=source_paths['code'], code_revision='a'*40,
                evaluation_protocol={'path': 'protocol.json', 'sha256': 'd'*64,
                                     'protocol_id': 'fixture'})
            self.usl_auto_chain_contract.bind_run_identity(run_root, identity, resume=False)
            self.assertTrue(self.usl_auto_chain_contract.bind_run_identity(
                run_root, identity, resume=True))
            changed = dict(identity, device='cuda:0')
            with self.assertRaisesRegex(ValueError, 'identity'):
                self.usl_auto_chain_contract.bind_run_identity(run_root, changed, resume=True)
        with tempfile.TemporaryDirectory() as directory:
            legacy_root = Path(directory)
            (legacy_root/'old-output').write_text('prior run')
            with self.assertRaisesRegex(ValueError, 'identity'):
                self.usl_auto_chain_contract.bind_run_identity(legacy_root, identity, resume=True)

    def test_completed_stage_is_sent_through_controller_resume_verification(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            run_root = Path(directory)
            ledger_dir = run_root/'controller_01_generate'
            ledger_dir.mkdir()
            (ledger_dir/'ledger.json').write_text(json.dumps({'status': 'completed'}))
            config_path = run_root/'config.json'
            manifest_path = run_root/'manifest.json'
            config = {'method': 'usl_net', 'execution_enabled': True, 'stages': ['generate']}
            config_path.write_text(json.dumps(config))
            manifest_path.write_text('{}')
            manifest_sha = self.usl_auto_chain_contract.file_sha256(manifest_path)
            config_sha = self.usl_auto_chain_contract.object_sha256(config)
            receipts = {}
            for name, claim in (('resource', {'resource_budget_measured': True,
                                              'resource_caps_measured': True}),
                                ('smoke', {'smoke_passed': True})):
                path = run_root/f'{name}.json'
                path.write_text(json.dumps({'schema_version': 1, 'receipt_complete': True,
                                            'config_sha256': config_sha,
                                            'manifest_sha256': manifest_sha, **claim}))
                receipts[f'{name}_evidence'] = {'path': str(path),
                                                'sha256': self.usl_auto_chain_contract.file_sha256(path)}
            gate_path = run_root/'gate.json'
            gate_path.write_text(json.dumps({
                'method': 'usl_net', 'stage': 'generate', 'execution_enabled': True,
                'gate_bound': True, 'launch_ready': True, 'resource_budget_measured': True,
                'resource_caps_measured': True, 'smoke_passed': True,
                'config_sha256': config_sha, 'input_manifest_sha256': manifest_sha, **receipts,
                'config_path': str(config_path), 'input_manifest_path': str(manifest_path),
            }))
            plan_path = run_root/'plan.json'
            plan_path.write_text(json.dumps({
                'protocol': 'w3-four-methods-v8', 'method': 'usl_net', 'controller_input': True,
                'run_root': str(run_root/'controller_01_generate'),
                'steps': [{'id': '01_generate', 'stage': 'generate', 'config': str(config_path),
                           'gate': str(gate_path), 'manifest': str(manifest_path),
                           'out': str(run_root/'usl_01_generate')}],
            }))
            prep_meta = {'plan_rel': str(plan_path), 'manifest_count': 1,
                         'gate_rel': str(gate_path), 'config_rel': str(config_path),
                         'manifest_path': str(manifest_path)}
            process = type('Process', (), {'wait': lambda self: 0})()
            with patch.object(self.usl_auto_chain_contract.subprocess, 'run', return_value=type(
                    'Result', (), {'returncode': 0, 'stdout': json.dumps(prep_meta), 'stderr': ''})()) as prep_run, \
                    patch.object(self.usl_auto_chain_contract.subprocess, 'Popen', return_value=process) as popen:
                self.usl_auto_chain_contract.run_stage(
                    run_root, '01_generate', run_root/'chain.log', epochs_per_cycle=20)
            controller_command = popen.call_args.args[0]
            self.assertIn('--resume', controller_command)
            prep_command = prep_run.call_args.args[0]
            self.assertIn('--reuse-existing', prep_command)

    def test_auto_chain_aborts_before_controller_execute_for_disabled_draft_gate(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root/'config.json'
            config_path.write_text(json.dumps({'method': 'usl_net', 'stages': ['generate']}))
            manifest_path = root/'manifest.json'; manifest_path.write_text('{}')
            gate_path = root/'gate.json'; gate_path.write_text(json.dumps({'execution_enabled': False}))
            plan_path = root/'plan.json'
            plan_path.write_text(json.dumps({
                'protocol': 'w3-four-methods-v8', 'method': 'usl_net', 'controller_input': False,
                'run_root': str(root/'controller_01_generate'),
                'steps': [{'id': '01_generate', 'stage': 'generate', 'config': str(config_path),
                           'gate': str(gate_path), 'manifest': str(manifest_path),
                           'out': str(root/'usl_01_generate')}],
            }))
            metadata = {'plan_rel': str(plan_path), 'manifest_count': 1,
                        'gate_rel': str(gate_path), 'config_rel': str(config_path),
                        'manifest_path': str(manifest_path)}
            prep_result = type('Result', (), {'returncode': 0,
                                               'stdout': json.dumps(metadata), 'stderr': ''})()
            with patch.object(self.usl_auto_chain_contract.subprocess, 'run', return_value=prep_result), \
                    patch.object(self.usl_auto_chain_contract.subprocess, 'Popen') as popen:
                with self.assertRaisesRegex(RuntimeError, 'gate|receipt|resource|smoke|plan'):
                    self.usl_auto_chain_contract.run_stage(root, '01_generate', root/'chain.log')
            popen.assert_not_called()

    def test_existing_evaluation_is_skipped_only_when_hashes_and_protocol_match(self):
        identity = {'code_revision': 'a'*40,
                    'manifest_sha256s': {
                        'evaluation': {'path': 'evaluation.json', 'sha256': 'b'*64},
                        'references': {'path': 'references.json', 'sha256': 'c'*64},
                    },
                    'evaluation_protocol': {'path': 'protocol.json', 'sha256': 'd'*64,
                                            'protocol_id': 'fixture'},
                    'code_sha256s': {
                        'scripts/evaluate_segmentation_v8.py': {'sha256': 'e'*64},
                        'plan-segmentacion/comun/evaluacion/evaluate_segmentation.py': {'sha256': 'f'*64},
                        'plan-segmentacion/comun/evaluacion/eval_inputs.py': {'sha256': '1'*64},
                    }}
        with tempfile.TemporaryDirectory() as directory:
            export = Path(directory)
            code_files = {name: item['sha256'] for name, item in identity['code_sha256s'].items()}
            report = {'method': 'usl_net', 'code_revision': 'a'*40,
                      'input_manifest_sha256': 'b'*64, 'reference_manifest_sha256': 'c'*64,
                      'evaluation_protocol': identity['evaluation_protocol'],
                      'code_files': code_files,
                      'code_sha256': self.usl_auto_chain_contract.object_sha256(code_files),
                      'prediction_threshold': 0.5, 'threshold_inclusive': True}
            report_path = export/'evaluation.json'
            report_path.write_text(json.dumps(report))
            receipt_path = export/'wandb.receipt.json'
            receipt_path.write_text(json.dumps({
                'evaluation_sha256': self.usl_auto_chain_contract.file_sha256(report_path),
                'evaluation_protocol_sha256': self.usl_auto_chain_contract.object_sha256(
                    report['evaluation_protocol']),
                'code_sha256': report['code_sha256'],
                'receipt_complete': True, 'uploaded': True, 'status': 'uploaded',
            }))
            self.assertEqual(self.usl_auto_chain_contract.validate_existing_evaluation(export, identity),
                             'uploaded')
            receipt = json.loads(receipt_path.read_text())
            receipt.update(receipt_complete=False, uploaded=False, status='offline-pending')
            receipt_path.write_text(json.dumps(receipt))
            self.assertEqual(self.usl_auto_chain_contract.validate_existing_evaluation(export, identity),
                             'pending')
            receipt.update(receipt_complete=True, uploaded=True, status='uploaded')
            receipt_path.write_text(json.dumps(receipt))
            report['evaluation_protocol'] = dict(identity['evaluation_protocol'], protocol_id='other')
            report_path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'protocol|receipt|hash'):
                self.usl_auto_chain_contract.validate_existing_evaluation(export, identity)

    def test_evaluation_requires_current_evaluator_hashes_to_match_run_identity(self):
        files = {name: self.usl_auto_chain_contract.file_sha256(
            self.usl_auto_chain_contract.ROOT/name) for name in
            self.usl_auto_chain_contract.EVALUATION_FILE_NAMES}
        identity = {'code_sha256s': {name: {'sha256': sha} for name, sha in files.items()}}
        self.assertTrue(self.usl_auto_chain_contract.validate_current_evaluator_identity(identity))
        identity['code_sha256s'][self.usl_auto_chain_contract.EVALUATION_FILE_NAMES[-1]]['sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'evaluator|source|code'):
            self.usl_auto_chain_contract.validate_current_evaluator_identity(identity)

    def test_pending_wandb_receipt_preserves_evaluation_and_stops_chain(self):
        from unittest.mock import patch
        code_files = {name: self.usl_auto_chain_contract.file_sha256(
            self.usl_auto_chain_contract.ROOT/name) for name in
            self.usl_auto_chain_contract.EVALUATION_FILE_NAMES}
        protocol = {'path': 'protocol.json', 'sha256': 'd'*64, 'protocol_id': 'fixture'}
        identity = {
            'code_revision': 'a'*40,
            'manifest_sha256s': {'evaluation': {'sha256': 'b'*64},
                                 'references': {'sha256': 'c'*64}},
            'evaluation_protocol': protocol,
            'code_sha256s': {name: {'sha256': value} for name, value in code_files.items()},
        }
        with tempfile.TemporaryDirectory() as directory:
            run_root = Path(directory)
            eval_out = run_root/'usl_10_evaluation'
            eval_out.mkdir()
            report = {'method': 'usl_net', 'code_revision': 'a'*40,
                      'input_manifest_sha256': 'b'*64, 'reference_manifest_sha256': 'c'*64,
                      'evaluation_protocol': protocol, 'code_files': code_files,
                      'code_sha256': self.usl_auto_chain_contract.object_sha256(code_files),
                      'prediction_threshold': .5, 'threshold_inclusive': True}
            report_path = eval_out/'evaluation.json'
            report_path.write_text(json.dumps(report))
            before = self.usl_auto_chain_contract.file_sha256(report_path)
            (eval_out/'wandb.receipt.json').write_text(json.dumps({
                'evaluation_sha256': before,
                'evaluation_protocol_sha256': self.usl_auto_chain_contract.object_sha256(protocol),
                'code_sha256': report['code_sha256'],
                'receipt_complete': False, 'uploaded': False, 'status': 'offline-pending',
            }))
            with patch.object(self.usl_auto_chain_contract.subprocess, 'Popen') as popen:
                state = self.usl_auto_chain_contract.run_final_evaluation(
                    run_root, run_root/'chain.log', identity)
            self.assertEqual(state, 'pending')
            popen.assert_not_called()
            self.assertEqual(self.usl_auto_chain_contract.file_sha256(report_path), before)


class SLEDTriDermPreparationContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        path = root / 'scripts/prepare_sled_triderm_stages_v8.py'
        spec = importlib.util.spec_from_file_location('sled_triderm_prep_contract', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.prep = module

    def _prepare_fixture(self, root, *, mismatch=False):
        from unittest.mock import patch
        from dermssl.segmentation_methods.common.protocol import FRESH_POOL_CONTRACT

        learning_manifest = root / 'learning.manifest.json'
        from dermssl.segmentation_methods.common.protocol import cohort_digest
        records = [
            {'image_id': f'2019-{index}', 'dataset': 'ISIC2019',
             'image_path': f'/images/2019-{index}.jpg', 'image_sha256': f'{index + 1:064x}'}
            for index in range(FRESH_POOL_CONTRACT['dataset_counts']['ISIC2019'])
        ]
        offset = len(records)
        records.extend(
            {'image_id': f'2020-{index}', 'dataset': 'ISIC2020',
             'image_path': f'/images/2020-{index}.jpg', 'image_sha256': f'{offset + index + 1:064x}'}
            for index in range(FRESH_POOL_CONTRACT['dataset_counts']['ISIC2020'])
        )
        expected_identity = cohort_digest(records)
        protocol = root / 'protocol.json'
        evaluation_rows = [
            {'image_id': f'eval-{index}', 'image_sha256': f'{len(records) + index + 1:064x}'}
            for index in range(FRESH_POOL_CONTRACT['evaluation_count'])
        ]
        evaluation_cohort_sha = cohort_digest(evaluation_rows)
        review_revision = 'fresh-protocol-review-1'
        evidence = {}
        for check in ('exclusions_verified', 'mask_content_validated', 'evaluation_masks_isolated'):
            evidence_path = root / f'{check}.json'
            evidence_path.write_text(json.dumps({
                'check': check,
                'verified': True,
                'review_revision': review_revision,
                'evaluation_cohort_sha256': evaluation_cohort_sha,
                'reference_cohort_sha256': '9' * 64,
                'learning_cohort_sha256s': [expected_identity],
            }), encoding='utf-8')
            evidence[check] = {'path': str(evidence_path), 'sha256': self.prep.digest(evidence_path)}
        protocol_doc = {
            'schema_version': 1,
            'regime': 'retrospective_public_benchmark',
            'protocol_id': 'test-protocol',
            'review_revision': review_revision,
            'accepted_by': 'user',
            'accepted_at': '2026-10-21',
            'patient_independence_accredited': False,
            'expert_masks_used_for_learning': False,
            'diagnoses_used_for_learning': False,
            'evaluation_cohort_sha256': evaluation_cohort_sha,
            'reference_cohort_sha256': '9' * 64,
            'reserved_images': evaluation_rows,
            'learning_cohort_sha256s': [expected_identity],
            'learning_pool_contract': FRESH_POOL_CONTRACT,
            'evaluation_manifest_sha256': FRESH_POOL_CONTRACT['evaluation_manifest_sha256'],
            'evaluation_count': FRESH_POOL_CONTRACT['evaluation_count'],
            'prediction_threshold': 0.5,
            'threshold_inclusive': True,
            'bootstrap_unit': 'image',
            'bootstrap_seed': 42,
            'bootstrap_replicates': 100,
            'evidence': evidence,
        }
        protocol.write_text(json.dumps(protocol_doc), encoding='utf-8')
        protocol_ref = {'path': str(protocol), 'protocol_id': 'test-protocol',
                        'sha256': self.prep.digest(protocol)}
        learning_doc = {
            'schema_version': 1, 'partition': 'train', 'count': len(records),
            'pool_contract': FRESH_POOL_CONTRACT, 'evaluation_protocol': protocol_ref,
            'eligibility': {
                'verified': True,
                'excludes_target_test': True,
                'patient_independence_accredited': False,
                'patient_lesion_groups_preserved': False,
                'deduplication_preserved': True,
                'source_manifest_sha256': FRESH_POOL_CONTRACT['source_pool_manifest_sha256'],
                'source_receipt_sha256': FRESH_POOL_CONTRACT['source_receipt_sha256'],
                'exclusions_sha256': FRESH_POOL_CONTRACT['exclusions_sha256'],
                'verification_revision': review_revision,
            },
            'records': records,
        }
        learning_manifest.write_text(json.dumps(learning_doc), encoding='utf-8')
        evaluation_manifest = root / 'evaluation.manifest.json'
        evaluation_manifest.write_text(json.dumps({
            'schema_version': 1, 'partition': 'evaluation',
            'count': FRESH_POOL_CONTRACT['evaluation_count'],
            'evaluation_protocol': protocol_ref,
            'records': evaluation_rows,
        }), encoding='utf-8')
        sled_run_root = root / 'sled-learning-generate'
        sled_run_root.mkdir()
        pseudo_file = root / 'pseudo.npy'
        pseudo_file.write_bytes(b'pseudo map bytes')
        pseudo_sha = self.prep.digest(pseudo_file)
        pseudo_manifest = sled_run_root / 'successful_pseudos_manifest.json'
        pseudo_records = records if not mismatch else [records[0]]
        pseudo_records = [dict(
            row,
            pseudo_paths=[str(pseudo_file)],
            pseudo_sha256s=[pseudo_sha],
            pseudo_provenance=[{
                'method': 'sled', 'producer_revision': 'r' * 40,
                'uses_expert_masks': False, 'uses_diagnoses': False,
            }],
        ) for row in pseudo_records]
        pseudo_manifest.write_text(json.dumps({
            'schema_version': 1,
            'partition': 'train',
            'count': len(pseudo_records),
            'pool_contract': FRESH_POOL_CONTRACT,
            'eligibility': learning_doc['eligibility'],
            'evaluation_protocol': protocol_ref,
            'records': pseudo_records,
        }),
                                   encoding='utf-8')
        summary = {
            'method': 'sled',
            'status': 'complete',
            'completion_state': 'completed',
            'input_manifest_sha256': self.prep.digest(learning_manifest),
            'input_cohort_sha256': expected_identity,
            'successful_count': len(pseudo_records),
        }
        (sled_run_root / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
        actual_digest = self.prep.digest
        image_sha_by_path = {row['image_path']: row['image_sha256'] for row in records}
        def digest_with_pinned_evaluation(path):
            if str(path) in image_sha_by_path:
                return image_sha_by_path[str(path)]
            if Path(path) == evaluation_manifest:
                return FRESH_POOL_CONTRACT['evaluation_manifest_sha256']
            return actual_digest(path)
        from dermssl.segmentation_methods.common import data as common_data
        patchers = (
            patch.object(self.prep, 'ROOT', root),
            patch.object(self.prep, 'digest', side_effect=digest_with_pinned_evaluation),
            patch.object(common_data, 'digest', side_effect=digest_with_pinned_evaluation),
            patch.object(self.prep.subprocess, 'check_output', return_value='a' * 40),
        )
        refs = {
            'learning_manifest_sha256': self.prep.digest(learning_manifest),
            'protocol_path': protocol,
            'protocol_sha256': self.prep.digest(protocol),
            'evaluation_manifest_path': evaluation_manifest,
            'evaluation_manifest_sha256': FRESH_POOL_CONTRACT['evaluation_manifest_sha256'],
        }
        return learning_manifest, sled_run_root, pseudo_manifest, expected_identity, patchers, refs

    def test_triderm_draft_is_disabled_and_bound_to_verified_sled_learning_cohort(self):
        from contextlib import ExitStack

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            learning_manifest, sled_root, pseudo_manifest, expected_identity, patchers, refs = \
                self._prepare_fixture(root)
            with ExitStack() as stack:
                for patcher in patchers:
                    stack.enter_context(patcher)
                meta = self.prep.prepare_stage(
                    root / 'triderm-run', sled_root, 'triderm_01_fit',
                    learning_manifest_path=learning_manifest, **refs, device='cpu', epochs=1,
                )

            config_path = root / meta['config_rel']
            gate_path = root / meta['gate_rel']
            plan_path = root / meta['plan_rel']
            receipt_path = root / meta['receipt_rel']
            config, gate, plan = [json.loads(path.read_text(encoding='utf-8'))
                                  for path in (config_path, gate_path, plan_path)]
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
            for payload in (config, gate, plan, receipt):
                for key in ('execution_enabled', 'execution_ready', 'launch_ready',
                            'training_started', 'candidate_consumable'):
                    self.assertIs(payload[key], False)
            self.assertEqual(gate['resource_budget_status'], 'pending')
            self.assertEqual(gate['smoke_status'], 'unverified')
            self.assertIs(gate['resource_budget_measured'], False)
            self.assertIs(gate['smoke_passed'], False)
            self.assertEqual(config['pseudo_teacher_method'], 'sled')
            self.assertEqual(config['learning_manifest_sha256'], self.prep.digest(learning_manifest))
            self.assertEqual(config['expected_pool_identity'], expected_identity)

            linked_manifest = Path(plan['steps'][0]['manifest'])
            self.assertNotEqual(linked_manifest, pseudo_manifest)
            linked_doc = json.loads(linked_manifest.read_text(encoding='utf-8'))
            self.assertEqual(linked_doc['eligibility']['learning_manifest_sha256'], self.prep.digest(learning_manifest))
            self.assertEqual(linked_doc['eligibility']['expected_pool_identity'], expected_identity)
            self.assertEqual(config['pseudo_manifest_sha256'], self.prep.digest(linked_manifest))
            receipt_ref = gate['preparation_receipt']
            self.assertEqual(receipt_ref['path'], meta['receipt_rel'])
            self.assertEqual(receipt_ref['sha256'], self.prep.digest(receipt_path))
            self.assertEqual(receipt['artifacts']['config']['canonical_sha256'],
                             self.prep._json_hash(config))
            gate_payload = dict(gate)
            gate_payload.pop('preparation_receipt')
            self.assertEqual(receipt['artifacts']['gate']['canonical_payload_sha256'],
                             self.prep._json_hash(gate_payload))
            self.assertEqual(receipt['artifacts']['plan']['canonical_sha256'],
                             self.prep._json_hash(plan))
            self.assertEqual(receipt['references']['protocol']['sha256'], refs['protocol_sha256'])
            self.assertEqual(receipt['references']['learning_manifest']['sha256'], refs['learning_manifest_sha256'])
            self.assertEqual(receipt['references']['teacher']['pseudo_manifest']['sha256'],
                             self.prep.digest(pseudo_manifest))

    def test_triderm_preparation_aborts_without_writing_when_sled_cohort_differs(self):
        from contextlib import ExitStack

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            learning_manifest, sled_root, _, _, patchers, refs = self._prepare_fixture(root, mismatch=True)
            with ExitStack() as stack:
                for patcher in patchers:
                    stack.enter_context(patcher)
                with self.assertRaisesRegex(ValueError, 'cohort|pool'):
                    self.prep.prepare_stage(
                        root / 'triderm-run', sled_root, 'triderm_01_fit',
                        learning_manifest_path=learning_manifest, **refs, device='cpu', epochs=1,
                    )
            self.assertFalse((root / 'plan-segmentacion').exists())

    def test_triderm_preparation_rejects_changed_pseudo_bytes(self):
        from contextlib import ExitStack

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            learning_manifest, sled_root, _, _, patchers, refs = self._prepare_fixture(root)
            (root / 'pseudo.npy').write_bytes(b'pseudo bytes changed after manifest creation')
            with ExitStack() as stack:
                for patcher in patchers:
                    stack.enter_context(patcher)
                with self.assertRaisesRegex(ValueError, 'Pseudo-label hash mismatch'):
                    self.prep.prepare_stage(
                        root / 'triderm-run', sled_root, 'triderm_01_fit',
                        learning_manifest_path=learning_manifest, **refs, device='cpu', epochs=1,
                    )
            self.assertFalse((root / 'plan-segmentacion').exists())

    def test_sled_preparation_rejects_historical_learning_cohort(self):
        from contextlib import ExitStack

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            learning_manifest, sled_root, _, _, patchers, refs = self._prepare_fixture(root)
            learning_doc = json.loads(learning_manifest.read_text(encoding='utf-8'))
            learning_doc['count'] = 34_784
            learning_manifest.write_text(json.dumps(learning_doc), encoding='utf-8')
            refs['learning_manifest_sha256'] = self.prep.digest(learning_manifest)
            with ExitStack() as stack:
                for patcher in patchers:
                    stack.enter_context(patcher)
                with self.assertRaisesRegex(ValueError, 'count|cohort|pool'):
                    self.prep.prepare_stage(
                        root / 'triderm-run', sled_root, 'triderm_01_fit',
                        learning_manifest_path=learning_manifest, **refs, device='cpu', epochs=1,
                    )
            self.assertFalse((root / 'plan-segmentacion').exists())

    def test_sled_preparation_rejects_protocol_without_reviewed_evidence(self):
        from contextlib import ExitStack

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            learning_manifest, sled_root, _, _, patchers, refs = self._prepare_fixture(root)
            protocol_path = refs['protocol_path']
            protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
            for key in ('schema_version', 'regime', 'review_revision', 'accepted_by', 'accepted_at',
                        'patient_independence_accredited', 'expert_masks_used_for_learning',
                        'diagnoses_used_for_learning', 'evaluation_cohort_sha256',
                        'reference_cohort_sha256', 'reserved_images', 'prediction_threshold',
                        'threshold_inclusive', 'bootstrap_unit', 'bootstrap_seed',
                        'bootstrap_replicates', 'evidence'):
                protocol.pop(key, None)
            protocol_path.write_text(json.dumps(protocol), encoding='utf-8')
            new_ref = {'path': str(protocol_path), 'protocol_id': protocol['protocol_id'],
                       'sha256': self.prep.digest(protocol_path)}
            learning_doc = json.loads(learning_manifest.read_text(encoding='utf-8'))
            learning_doc['evaluation_protocol'] = new_ref
            learning_manifest.write_text(json.dumps(learning_doc), encoding='utf-8')
            (sled_root / 'summary.json').write_text(json.dumps({
                'method': 'sled', 'status': 'complete', 'completion_state': 'completed',
                'input_manifest_sha256': self.prep.digest(learning_manifest),
                'input_cohort_sha256': protocol['learning_cohort_sha256s'][0],
                'successful_count': learning_doc['count'],
            }), encoding='utf-8')
            pseudo_path = sled_root / 'successful_pseudos_manifest.json'
            pseudo_doc = json.loads(pseudo_path.read_text(encoding='utf-8'))
            pseudo_doc['evaluation_protocol'] = new_ref
            pseudo_path.write_text(json.dumps(pseudo_doc), encoding='utf-8')
            refs.update({
                'learning_manifest_sha256': self.prep.digest(learning_manifest),
                'protocol_sha256': new_ref['sha256'],
            })

            with ExitStack() as stack:
                for patcher in patchers:
                    stack.enter_context(patcher)
                with self.assertRaisesRegex(ValueError, 'protocol|evidence|reviewed'):
                    self.prep.prepare_stage(
                        root / 'triderm-run', sled_root, 'triderm_01_fit',
                        learning_manifest_path=learning_manifest, **refs, device='cpu', epochs=1,
                    )
            self.assertFalse((root / 'plan-segmentacion').exists())

    def test_triderm_preparation_refuses_to_overwrite_same_cohort_package(self):
        from contextlib import ExitStack

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            learning_manifest, sled_root, _, _, patchers, refs = self._prepare_fixture(root)
            with ExitStack() as stack:
                for patcher in patchers:
                    stack.enter_context(patcher)
                self.prep.prepare_stage(
                    root / 'triderm-run', sled_root, 'triderm_01_fit',
                    learning_manifest_path=learning_manifest, **refs, device='cpu', epochs=1,
                )
                with self.assertRaisesRegex(FileExistsError, 'exists|overwrite'):
                    self.prep.prepare_stage(
                        root / 'triderm-run', sled_root, 'triderm_01_fit',
                        learning_manifest_path=learning_manifest, **refs, device='cpu', epochs=1,
                    )


class USLSaliencyDiagnostics(unittest.TestCase):
    def test_diagnostics_preserve_raw_and_normalized_dispersion_without_maps(self):
        from dermssl.w3_components import USLTextPolicy, usl_text_pseudolabel
        from dermssl.segmentation_methods.common import inference as module
        saliency = np.array([[.1, .35, .5], [.65, .8, .9]], dtype=np.float64)
        _, audit = usl_text_pseudolabel(saliency, USLTextPolicy(min_area=1, connectivity=4))
        diagnostics = module.usl_saliency_diagnostics(
            saliency, np.array([[-2., 0., 2.], [-1., 1., 3.]]),
            USLTextPolicy(min_area=1), selection_audit=audit)
        self.assertAlmostEqual(diagnostics['saliency_mean'], float(saliency.mean()))
        self.assertAlmostEqual(diagnostics['raw_spatial_logit_std'], float(np.std([[-2., 0., 2.], [-1., 1., 3.]])))
        self.assertEqual(diagnostics['fraction_below_low'], 1/6)
        self.assertEqual(diagnostics['fraction_uncertain'], 3/6)
        self.assertEqual(diagnostics['fraction_above_high'], 2/6)
        self.assertAlmostEqual(diagnostics['selected_component_fraction'], audit['selected_area']/saliency.size)
        self.assertNotIn('saliency_map', diagnostics)


if __name__ == '__main__':
    unittest.main()
