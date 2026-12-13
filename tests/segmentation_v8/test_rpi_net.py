import unittest
from unittest.mock import patch
import numpy as np
import torch
import dermssl.segmentation_methods.rpi_net.pseudolabels as rpi_pseudolabels
from torch.nn import functional as F
from dermssl.segmentation_methods.rpi_net.model import RPINet,CrossAttention,PseudoInteraction,adaptive_average_tokens
from dermssl.segmentation_methods.rpi_net.loss import dynamic_uncertainty_loss
from dermssl.segmentation_methods.rpi_net.pseudolabels import (
    _torch_cuda_kmeans,
    cluster_foreground,
    gradcampp_energy,
)
from dermssl.segmentation_methods.rpi_net.seeds import RPISeedGenerator
from dermssl.w3_components import DegenerateCase
from test_usl_net import TinyEncoder


class RPITest(unittest.TestCase):
    def test_token_pool_matches_reference_values_and_gradients(self):
        for height, width, grid in ((16,16,(4,4)), (7,9,(4,5)), (2,3,(5,4))):
            with self.subTest(shape=(height,width), grid=grid):
                x=torch.randn(2,3,height,width,dtype=torch.float64,requires_grad=True)
                reference=x.detach().clone().requires_grad_(True)
                actual=adaptive_average_tokens(x,grid)
                expected=F.adaptive_avg_pool2d(reference,grid)
                weights=torch.randn_like(actual)
                torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
                actual.backward(weights);expected.backward(weights)
                torch.testing.assert_close(x.grad,reference.grad,rtol=1e-12,atol=1e-12)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for regression')
    def test_token_pool_cuda_backward_is_repeatable(self):
        previous=torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            for height,width,grid in ((16,16,(4,4)), (7,9,(4,5))):
                base=torch.arange(2*3*height*width,device='cuda',dtype=torch.float32).reshape(2,3,height,width)
                outputs=[];gradients=[]
                for _ in range(2):
                    x=base.detach().clone().requires_grad_(True)
                    pooled=adaptive_average_tokens(x,grid)
                    pooled.square().sum().backward()
                    outputs.append(pooled.detach());gradients.append(x.grad.detach())
                self.assertTrue(torch.equal(outputs[0],outputs[1]))
                self.assertTrue(torch.equal(gradients[0],gradients[1]))
        finally:
            torch.use_deterministic_algorithms(previous)


    def test_attention_matches_scaled_dot_product_equation(self):
        attention=CrossAttention(2)
        with torch.no_grad():
            for layer in [attention.q,attention.k,attention.v]:layer.weight.copy_(torch.eye(2));layer.bias.zero_()
        q=torch.tensor([[[1.,0.],[0.,1.]]]);k=torch.tensor([[[2.,0.],[0.,2.]]])
        expected=torch.softmax(q@k.transpose(1,2)/(2**.5),dim=-1)@k
        torch.testing.assert_close(attention(q,k),expected)
    def test_other_sources_affect_pia(self):
        torch.manual_seed(7);module=PseudoInteraction(4);image=torch.rand(1,4,4)
        maps=[torch.rand(1,4,4) for _ in range(4)]
        before=module(image,maps)[0];maps[3]=maps[3]+2
        after=module(image,maps)[0];self.assertFalse(torch.allclose(before,after))
    def test_dul_equation_at_zero_sigma_and_extremes(self):
        logits=torch.zeros(2,1,8,8,requires_grad=True);target=torch.ones(2,4,8,8)
        sigma=torch.zeros_like(target,requires_grad=True)
        loss,meta=dynamic_uncertainty_loss(logits,target,sigma)
        self.assertAlmostEqual(float(loss.detach()),float(np.log(2)),places=5)
        loss.backward();self.assertTrue(torch.isfinite(sigma.grad).all())
        torch.testing.assert_close(meta['alpha_normalized'].sum(1),torch.ones(2))
        extreme=torch.full_like(target,100.,requires_grad=True)
        loss,meta=dynamic_uncertainty_loss(logits,target,extreme)
        self.assertTrue(torch.isfinite(loss));self.assertEqual(float(meta['sigma_clipped_fraction']),1.)
    def test_image_only_inference_and_all_branches_receive_gradients(self):
        model=RPINet(TinyEncoder(),TinyEncoder(in_channels=1),width=8,token_grid=4)
        image=torch.rand(2,3,16,16);target=(torch.rand(2,4,16,16)>.5).float()
        output=model(image,target);loss,_=dynamic_uncertainty_loss(output['logits'],target,output['sigma']);loss.backward()
        self.assertGreater(model.uncertainty.weight.grad.abs().sum(),0)
        self.assertGreater(model.segmentation.weight.grad.abs().sum(),0)
        model.eval()
        with torch.no_grad():torch.testing.assert_close(model(image)['logits'],model(image,target)['logits'])
    def test_feature_clustering_polarity_and_class_agnostic_cam(self):
        features=np.ones((8,8,2));features[2:6,2:6]=5
        mask=cluster_foreground(features,(16,16),seed=42)
        explicit_cpu=cluster_foreground(features,(16,16),seed=42,backend='sklearn_cpu')
        self.assertTrue(np.array_equal(mask,explicit_cpu))
        self.assertEqual(mask[8,8],1);self.assertEqual(mask[0,0],0)
        activation=torch.arange(16.).reshape(1,1,4,4).requires_grad_(True)
        cam=gradcampp_energy(activation,(8,8))
        self.assertEqual(cam.shape,(1,1,8,8));self.assertTrue(torch.isfinite(cam).all())

    def test_torch_cuda_kmeans_requires_cuda_backend_explicitly(self):
        features=torch.zeros((8,8,2),dtype=torch.float32)
        features[2:6,2:6]=5
        with self.assertRaisesRegex(ValueError,'CUDA'):
            cluster_foreground(features,(16,16),backend='torch_cuda')

    def test_torch_kmeans_returns_labels_and_inertia_for_final_centers(self):
        flat=torch.tensor([[0.0],[0.1],[0.2],[0.3],[0.4],[0.5],[0.6],[0.7]],
                          dtype=torch.float32)
        labels,centers,inertia=_torch_cuda_kmeans(flat,seed=13,n_init=3)
        expected=(((flat[:,None,:]-centers[None,:,:])**2).sum(dim=2)).argmin(dim=1)
        self.assertTrue(torch.equal(labels,expected))
        expected_inertia=((flat-centers[labels])**2).sum()
        torch.testing.assert_close(inertia,expected_inertia)

    def test_torch_kmeans_collapsed_labels_are_degenerate(self):
        collapsed_labels=torch.zeros((4,4),dtype=torch.long)
        with self.assertRaisesRegex(DegenerateCase,'empty cluster'):
            rpi_pseudolabels._validate_cluster_occupancy(collapsed_labels)

    def test_torch_kmeans_abstains_when_every_restart_is_empty(self):
        flat=torch.zeros((4,1),dtype=torch.float32)
        collapsed_labels=torch.zeros((4,),dtype=torch.long)
        centers=torch.tensor([[0.0],[1.0]])
        restarts=[(collapsed_labels,centers),(collapsed_labels,centers)]
        with self.assertRaisesRegex(DegenerateCase,'every initialization'):
            rpi_pseudolabels._select_best_kmeans_restart(flat,restarts)

    def test_torch_kmeans_selector_skips_empty_restart_before_comparing_inertia(self):
        flat=torch.zeros((4,1),dtype=torch.float32)
        empty_labels=torch.zeros((4,),dtype=torch.long)
        valid_labels=torch.tensor([0,0,1,1],dtype=torch.long)
        empty_centers=torch.tensor([[0.0],[10.0]])
        better_valid_centers=torch.tensor([[1.0],[2.0]])
        worse_valid_centers=torch.tensor([[3.0],[4.0]])
        labels,centers,inertia=rpi_pseudolabels._select_best_kmeans_restart(
            flat,
            [(empty_labels,empty_centers),
             (valid_labels,worse_valid_centers),
             (valid_labels,better_valid_centers)],
        )
        self.assertTrue(torch.equal(labels,valid_labels))
        self.assertTrue(torch.equal(centers,better_valid_centers))
        torch.testing.assert_close(inertia,torch.tensor(10.0))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for RPI KMeans')
    def test_torch_cuda_kmeans_is_deterministic_and_preserves_mask_contract(self):
        features=torch.ones((8,8,2),device='cuda')
        features[2:6,2:6]=5
        first=cluster_foreground(features,(16,16),seed=42,backend='torch_cuda')
        second=cluster_foreground(features,(16,16),seed=42,backend='torch_cuda')
        self.assertIsInstance(first,np.ndarray)
        self.assertEqual(first.shape,(16,16))
        self.assertTrue(np.isin(first,[0,1]).all())
        self.assertTrue(np.array_equal(first,second))
        self.assertEqual(first[8,8],1)
        self.assertEqual(first[0,0],0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for RPI KMeans')
    def test_torch_cuda_kmeans_abstains_on_constant_features(self):
        features=torch.ones((8,8,2),device='cuda')
        with self.assertRaisesRegex(DegenerateCase,'Constant'):
            cluster_foreground(features,(8,8),backend='torch_cuda')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for RPI KMeans')
    def test_torch_cuda_kmeans_abstains_on_border_tie(self):
        features=torch.zeros((8,8,2),device='cuda')
        features[:,4:]=5
        with self.assertRaisesRegex(DegenerateCase,'Ambiguous cluster polarity'):
            cluster_foreground(features,(8,8),backend='torch_cuda')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for RPI KMeans')
    def test_seed_generator_keeps_clustering_features_on_cuda(self):
        class TinySource(torch.nn.Module):
            def shallow_features(self,images):
                return F.adaptive_avg_pool2d(images,(4,4))
            def forward(self,images):
                return [F.adaptive_avg_pool2d(images,(4,4))]

        observed=[]
        def cluster(features,output_size,**kwargs):
            observed.append((features.device.type,kwargs['backend']))
            return np.zeros(output_size,dtype=np.float32)

        class TinyDino(torch.nn.Module):
            def forward(self,images):
                return F.adaptive_avg_pool2d(images,(4,4))

        generator=RPISeedGenerator(TinySource(),TinySource(),TinyDino(),
                                   kmeans_backend='torch_cuda').cuda()
        cam=torch.full((1,1,16,16),0.5,device='cuda')
        with patch('dermssl.segmentation_methods.rpi_net.seeds.gradcampp_energy',return_value=cam), \
             patch('dermssl.segmentation_methods.rpi_net.seeds.cluster_foreground',side_effect=cluster):
            result=generator(torch.rand(1,3,16,16,device='cuda'))
        self.assertEqual(observed,[('cuda','torch_cuda')]*3)
        self.assertEqual(result.shape,(1,4,16,16))


if __name__=='__main__':unittest.main()
