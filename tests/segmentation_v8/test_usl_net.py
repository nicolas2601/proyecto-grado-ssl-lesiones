import unittest
import torch
from torch import nn
from dermssl.segmentation_methods.usl_net.model import USLStudent,ContrastiveFusion,USLSeedGenerator
from dermssl.segmentation_methods.usl_net.ccam import existing_ccam_loss
from dermssl.segmentation_methods.common.ssl import simclr_loss,ContrastiveEncoder,MomentumContrast,MoCoV3
from dermssl.segmentation_methods.common.dino import PatchTransformer,DinoDistillation


class TinyEncoder(nn.Module):
    channels=(4,8,16)
    def __init__(self,in_channels=3):
        super().__init__();self.layers=nn.ModuleList([nn.Conv2d(in_channels,4,3,padding=1),nn.Conv2d(4,8,3,stride=2,padding=1),nn.Conv2d(8,16,3,stride=2,padding=1),nn.Conv2d(16,32,3,padding=1)])
    def forward(self,x):
        result=[]
        for layer in self.layers:x=layer(x).relu();result.append(x)
        return tuple(result)


class USLTest(unittest.TestCase):
    def test_student_gradient_and_ignore(self):
        model=USLStudent(TinyEncoder());x=torch.rand(2,3,16,16)
        target=torch.zeros(2,1,16,16);target[:,:,4:12,4:12]=1;target[:,:,:2]=.5
        outputs=model(x);outputs['logits'].retain_grad();loss=model.loss(outputs,target)
        loss.backward();self.assertEqual(outputs['logits'].shape,target.shape)
        self.assertEqual(outputs['logits'].grad[:,:,:2].abs().sum(),0)
        self.assertGreater(model.decoder.output.weight.grad.abs().sum(),0)
    def test_frozen_three_source_fusion_and_ccam_objective(self):
        encoders={name:TinyEncoder() for name in ('simclr','mocov1','mocov2')}
        fusion=ContrastiveFusion(encoders);model=USLSeedGenerator(fusion,channels=3*(16+32))
        x=torch.rand(2,3,16,16);features=fusion(x)
        foreground=1-torch.sigmoid(model.ccam.background(features))
        loss=existing_ccam_loss(features,foreground);loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertIsNotNone(model.ccam.background.weight.grad)
        self.assertTrue(all(p.grad is None for p in fusion.parameters()))
    def test_simclr_prefers_matched_pairs(self):
        first=torch.eye(4);matched=simclr_loss(first,first,temperature=.1)
        wrong=simclr_loss(first,first.roll(1,0),temperature=.1)
        self.assertLess(matched,wrong)
    def test_moco_queue_wrap_and_backward(self):
        encoder=ContrastiveEncoder('mocov1',projection_dim=4,backbone=TinyEncoder(),pooled_channels=32)
        model=MomentumContrast(encoder,dimension=4,queue_size=3)
        loss=model(torch.rand(2,3,8,8),torch.rand(2,3,8,8));loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertEqual(int(model.pointer),2)
        model(torch.rand(2,3,8,8),torch.rand(2,3,8,8));self.assertEqual(int(model.pointer),1)
        self.assertTrue(all(p.grad is None for p in model.key.parameters()))
    def test_local_mocov3_and_dino_gradients(self):
        encoder=ContrastiveEncoder('mocov2',projection_dim=4,backbone=TinyEncoder(),pooled_channels=32)
        v3=MoCoV3(encoder,dimension=4);loss=v3(torch.rand(2,3,8,8),torch.rand(2,3,8,8));loss.backward()
        self.assertTrue(torch.isfinite(loss))
        vit=PatchTransformer(dimension=8,depth=1,heads=2,patch_size=4,image_size=16)
        dino=DinoDistillation(vit,dimension=8,out_dim=16)
        loss=dino(torch.rand(2,3,16,16),torch.rand(2,3,16,16));loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertEqual(vit(torch.rand(2,3,16,16)).shape,(2,8,4,4))
        self.assertTrue(all(p.grad is None for p in dino.teacher_backbone.parameters()))
    def test_contrastive_fusion_and_generator_profiles(self):
        encoders = {name: TinyEncoder() for name in ('simclr', 'mocov1', 'mocov2')}
        with self.assertRaises(ValueError):
            ContrastiveFusion(encoders, profile='unknown_profile')
        fus_legacy = ContrastiveFusion(encoders, profile='legacy_v8')
        gen_legacy = USLSeedGenerator(fus_legacy, channels=3*(16+32), profile='legacy_v8')
        self.assertFalse(gen_legacy.ccam.normalize_logits)
        fus_stab = ContrastiveFusion(encoders, profile='ccam_stabilized_v1')
        gen_stab = USLSeedGenerator(fus_stab, channels=3*(16+32), profile='ccam_stabilized_v1')
        self.assertTrue(gen_stab.ccam.normalize_logits)
        fus_direct = ContrastiveFusion(encoders, profile='ccam_direct_v1')
        gen_direct = USLSeedGenerator(fus_direct, channels=3*(16+32), profile='ccam_direct_v1')
        self.assertFalse(gen_direct.ccam.normalize_logits)
        with self.assertRaises(ValueError):
            USLSeedGenerator(fus_direct, channels=3*(16+32), profile='ccam_stabilized_v1')
    def test_direct_profile_allows_asymmetric_saliency_distribution(self):
        encoders = {name: TinyEncoder() for name in ('simclr', 'mocov1', 'mocov2')}
        gen_stab = USLSeedGenerator(ContrastiveFusion(encoders, profile='ccam_stabilized_v1'),
                                    channels=3*(16+32), profile='ccam_stabilized_v1')
        gen_direct = USLSeedGenerator(ContrastiveFusion(encoders, profile='ccam_direct_v1'),
                                      channels=3*(16+32), profile='ccam_direct_v1')
        with torch.no_grad():
            gen_stab.ccam.background.bias.fill_(5.0)
            gen_direct.ccam.background.bias.fill_(5.0)
        x = torch.rand(2, 3, 16, 16)
        saliency_stab = gen_stab(x)
        saliency_direct = gen_direct(x)
        self.assertAlmostEqual(float(saliency_stab.detach().mean()), 0.50, delta=0.08)
        self.assertLess(float(saliency_direct.detach().mean()), 0.10)


if __name__=='__main__':unittest.main()
