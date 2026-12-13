"""Source-bank integration for RPI's four pseudo-label generators."""
import torch
from torch import nn
import numpy as np
from dermssl.w3_components import DegenerateCase
from .pseudolabels import cluster_foreground,gradcampp_energy


class RPISourceDegenerateCase(DegenerateCase):
    """Degenerate source output annotated with its RPI pseudo-label branch."""

    def __init__(self, error, source, source_role):
        super().__init__(str(error))
        self.source = source
        self.source_role = source_role


def _source_result(operation, source, source_role):
    try:
        return operation()
    except DegenerateCase as error:
        raise RPISourceDegenerateCase(error, source, source_role) from error


class RPISeedGenerator(nn.Module):
    def __init__(self,mocov3,mocov2,dino,kmeans_backend='sklearn_cpu'):
        super().__init__();self.mocov3=mocov3;self.mocov2=mocov2;self.dino=dino
        if kmeans_backend not in {'sklearn_cpu','torch_cuda'}:
            raise ValueError(f'Unsupported KMeans backend: {kmeans_backend}')
        if kmeans_backend=='torch_cuda' and not torch.cuda.is_available():
            raise ValueError('torch_cuda KMeans requested but CUDA is unavailable')
        self.kmeans_backend=kmeans_backend
        for p in self.parameters():p.requires_grad_(False)
    def forward(self,images,seed=42):
        # Required gradient is only for class-agnostic CAM, no diagnostic head.
        image=images.detach().clone().requires_grad_(True)
        self.mocov3.eval();self.mocov2.eval();self.dino.eval()
        shallow3=self.mocov3.shallow_features(image)
        deep3=self.mocov3(image)[-1]
        cam=_source_result(
            lambda: gradcampp_energy(deep3,images.shape[-2:]), "mocov3", "P2"
        ).cpu().numpy()[:,0]
        shallow2=self.mocov2.shallow_features(image).detach().permute(0,2,3,1)
        dino=self.dino(image).detach().permute(0,2,3,1)
        shallow3=shallow3.detach().permute(0,2,3,1)
        sources=[]
        for i in range(len(images)):
            output_size=images.shape[-2:]
            cam_i=cam[i]
            if (cam_i.shape!=tuple(output_size) or not np.isfinite(cam_i).all()
                    or ((cam_i<0)|(cam_i>1)).any()):
                raise ValueError('Aligned foreground CAM in [0,1] required')
            # Preserve the original four-source order: P1=MoCo v3 clustering,
            # P2=MoCo v3 GradCAM++, P3=MoCo v2 clustering, P4=DINO clustering.
            p1=_source_result(
                lambda: cluster_foreground(shallow3[i],output_size,seed=seed,backend=self.kmeans_backend),
                "mocov3","P1")
            p3=_source_result(
                lambda: cluster_foreground(shallow2[i],output_size,seed=seed,backend=self.kmeans_backend),
                "mocov2","P3")
            p4=_source_result(
                lambda: cluster_foreground(dino[i],output_size,seed=seed,backend=self.kmeans_backend),
                "dino","P4")
            sources.append(np.stack((p1,cam_i,p3,p4)))
        return np.stack(sources)
