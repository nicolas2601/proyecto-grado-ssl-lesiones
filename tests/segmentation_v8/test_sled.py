import unittest
from unittest.mock import patch
import numpy as np
from dermssl.segmentation_methods.sled.entropy import structural_entropy,merge_and_refine
from dermssl.segmentation_methods.sled.pipeline import segment,SLEDConfig,ght_threshold
from dermssl.w3_components import DegenerateCase


class SLEDTest(unittest.TestCase):
    def test_entropy_matches_two_level_definition(self):
        a=np.array([[0,3,.1,.1],[3,0,.1,.1],[.1,.1,0,3],[.1,.1,3,0]])
        labels=np.array([0,0,1,1]);degree=a.sum(1);volume=a.sum();expected=0.
        for c in [0,1]:
            members=labels==c;v=degree[members].sum();boundary=a[np.ix_(members,~members)].sum()
            expected-=boundary/volume*np.log2(v/volume)
            expected-=np.sum(degree[members]/volume*np.log2(degree[members]/v))
        self.assertAlmostEqual(structural_entropy(a,labels),expected)
    def test_greedy_and_relocation_do_not_increase_entropy(self):
        rng=np.random.default_rng(4);a=rng.uniform(0,1,(20,20));a=(a+a.T)/2;np.fill_diagonal(a,0)
        labels,audit=merge_and_refine(a,max_refinement_passes=5)
        self.assertLessEqual(structural_entropy(a,labels),structural_entropy(a,np.arange(20))+1e-8)
        self.assertTrue(np.all(np.diff(audit['entropy_trace'])<=1e-8))
        again,_=merge_and_refine(a,max_refinement_passes=5);np.testing.assert_array_equal(labels,again)
    def test_end_to_end_synthetic_is_deterministic(self):
        yy,xx=np.indices((64,64));base=180+(xx//4)+(yy//5)
        image=np.stack((base,base-5,base-10),axis=-1).astype(np.uint8)
        lesion=((yy-32)/14)**2+((xx-32)/12)**2<1
        image[lesion]=np.stack((45+xx[lesion]//3,35+yy[lesion]//4,30+xx[lesion]//5),axis=-1)
        cfg=SLEDConfig(scales=(20,35),self_tuning_k=3,knn_k=5,trees=20,refinement_passes=3)
        one=segment(image,cfg=cfg);two=segment(image,cfg=cfg)
        np.testing.assert_array_equal(one['mask'],two['mask'])
        self.assertEqual(one['mask'].shape,(64,64));self.assertTrue(np.isfinite(one['probability']).all())
        self.assertTrue(one['mask'].any());self.assertFalse(one['mask'].all())
    def test_constant_and_zero_volume_abstain(self):
        with self.assertRaises(DegenerateCase):merge_and_refine(np.zeros((4,4)))
        with self.assertRaises(DegenerateCase):ght_threshold(np.ones(30))
        with self.assertRaises((DegenerateCase,ValueError)):segment(np.full((32,32,3),150,np.uint8),cfg=SLEDConfig(scales=(10,)))

    def test_degenerate_scale_preserves_sled_stage_and_scale(self):
        image=np.indices((32,32)).sum(axis=0).astype(np.uint8)
        image=np.repeat(image[...,None],3,axis=2)
        with patch('dermssl.segmentation_methods.sled.pipeline.single_scale',
                   side_effect=DegenerateCase('No between-class contrast at this scale')), \
             patch('dermssl.segmentation_methods.sled.pipeline.rgb2gray',
                   return_value=np.ones((32,32))):
            with self.assertRaises(DegenerateCase) as raised:
                segment(image,cfg=SLEDConfig(scales=(10,)))
        self.assertEqual(raised.exception.stage_detail,'scale_analysis')
        self.assertEqual(raised.exception.scale,10)
        self.assertEqual(raised.exception.cause,'No between-class contrast at this scale')

    def test_background_polarity_uses_luminance_when_area_majority_disagrees(self):
        from dermssl.segmentation_methods.sled import pipeline

        labels=np.array([[0,0,1,1],[0,0,1,1],[0,0,1,1],[2,2,3,3]])
        rgb=np.zeros((4,4,3),dtype=np.uint8)
        rgb[labels<2]=(255,0,0)
        rgb[labels>=2]=(0,255,255)
        fitted={}

        class Forest:
            def __init__(self,**kwargs):pass
            def fit(self,colors):
                fitted['colors']=colors.copy()
                return self
            def decision_function(self,colors):return np.arange(len(colors),dtype=float)

        with (
            patch.object(pipeline,'slic',return_value=labels),
            patch.object(pipeline,'affinity',return_value=np.zeros((4,4))),
            patch.object(pipeline,'merge_and_refine',return_value=(np.array([0,0,1,1]),{})),
            patch.object(pipeline,'IsolationForest',Forest),
            patch.object(pipeline,'normalize_sled_scores',side_effect=lambda values:values),
        ):
            pipeline.single_scale(rgb,np.ones((4,4),dtype=bool),3,pipeline.SLEDConfig())

        np.testing.assert_allclose(fitted['colors'],np.array([[0.,1.,1.],[0.,1.,1.]]))


    def test_normal_segmentation_reports_status_ok(self):
        yy, xx = np.indices((64, 64))
        base = 180 + (xx // 4) + (yy // 5)
        image = np.stack((base, base - 5, base - 10), axis=-1).astype(np.uint8)
        lesion = ((yy - 32) / 14) ** 2 + ((xx - 32) / 12) ** 2 < 1
        image[lesion] = np.stack((45 + xx[lesion] // 3, 35 + yy[lesion] // 4, 30 + xx[lesion] // 5), axis=-1)
        cfg = SLEDConfig(scales=(20, 35), self_tuning_k=3, knn_k=5, trees=20, refinement_passes=3)
        res = segment(image, cfg=cfg)
        self.assertEqual(res['status'], 'ok')
        self.assertFalse(res['metadata']['is_fallback'])


if __name__=='__main__':unittest.main()
