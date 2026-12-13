"""Four-source pseudo construction from reviewed SSL features, never diagnoses."""
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.cluster import KMeans
from dermssl.w3_components import DegenerateCase


def _validate_cluster_occupancy(labels):
    """Reject degenerate two-cluster assignments instead of making a false mask."""
    counts=torch.bincount(labels.reshape(-1),minlength=2)
    if counts[0]==0 or counts[1]==0:
        raise DegenerateCase('KMeans produced an empty cluster')
    return counts


def _select_best_kmeans_restart(flat, restarts):
    """Choose the lowest-inertia nondegenerate restart, or abstain if none qualify."""
    best_labels=None
    best_centers=None
    best_inertia=None
    for labels,centers in restarts:
        try:
            _validate_cluster_occupancy(labels)
        except DegenerateCase:
            continue
        inertia=((flat-centers[labels])**2).sum()
        if best_inertia is None or inertia<best_inertia:
            best_labels=labels
            best_centers=centers
            best_inertia=inertia
    if best_labels is None:
        raise DegenerateCase('KMeans produced an empty cluster in every initialization')
    return best_labels,best_centers,best_inertia


def _torch_cuda_kmeans(flat, *, seed, n_init):
    """CUDA Lloyd KMeans with k-means++ starts; intentionally not sklearn-bitwise-equivalent."""
    restarts=[]
    variance=flat.var(dim=0,unbiased=False).mean().clamp_min(torch.finfo(flat.dtype).eps)
    for restart in range(n_init):
        generator=torch.Generator(device=flat.device)
        generator.manual_seed((int(seed)+restart) % (2**63-1))
        first=torch.randint(flat.shape[0],(1,),device=flat.device,generator=generator)
        centers=[flat[first[0]]]
        closest=((flat-centers[0])**2).sum(dim=1)
        for _ in range(1,2):
            total=closest.sum()
            if total <= 0:
                candidate=torch.randint(flat.shape[0],(1,),device=flat.device,generator=generator)
            else:
                candidate=torch.multinomial(closest/total,1,generator=generator)
            centers.append(flat[candidate[0]])
            closest=torch.minimum(closest,((flat-centers[-1])**2).sum(dim=1))
        centers=torch.stack(centers)
        previous=None
        for _ in range(300):
            distances=((flat[:,None,:]-centers[None,:,:])**2).sum(dim=2)
            labels=distances.argmin(dim=1)
            if previous is not None and torch.equal(labels,previous):
                break
            previous=labels
            updated=[]
            for cluster in range(2):
                members=flat[labels==cluster]
                updated.append(members.mean(dim=0) if members.shape[0] else centers[cluster])
            updated=torch.stack(updated)
            shift=((updated-centers)**2).sum(dim=1).mean()
            centers=updated
            if shift <= variance*1e-4:
                break
        # Reassign after convergence so labels and inertia correspond to the
        # final centers, including when the tolerance check ended the loop.
        final_distances=((flat[:,None,:]-centers[None,:,:])**2).sum(dim=2)
        labels=final_distances.argmin(dim=1)
        restarts.append((labels,centers))
    return _select_best_kmeans_restart(flat,restarts)


def cluster_foreground(features, output_size, *, seed=42, n_init=10, backend='sklearn_cpu'):
    """Cluster HWC features; sklearn stays the default, CUDA is explicitly opt-in.

    The CUDA backend uses float32 PyTorch KMeans with k-means++ and Lloyd updates.
    It preserves the two-cluster, seed, border-polarity, and abstention contracts,
    but floating-point and initialization details can differ from scikit-learn.
    """
    if backend not in {'sklearn_cpu','torch_cuda'}:
        raise ValueError(f'Unsupported KMeans backend: {backend}')
    if backend=='torch_cuda':
        if not torch.cuda.is_available():
            raise ValueError('torch_cuda KMeans requested but CUDA is unavailable')
        if not isinstance(features,torch.Tensor) or features.device.type!='cuda':
            raise ValueError('torch_cuda KMeans requires an HWC CUDA feature tensor')
        if features.ndim!=3 or not torch.isfinite(features).all() or min(features.shape[:2])<2:
            raise ValueError('Finite HWC feature grid required')
        height,width,_=features.shape
        flat=features.reshape(-1,features.shape[-1]).to(dtype=torch.float32)
        if torch.unique(flat,dim=0).shape[0]<2:
            raise DegenerateCase('Constant SSL feature grid')
        labels,_,_=_torch_cuda_kmeans(flat,seed=seed,n_init=n_init)
        labels=labels.reshape(height,width)
        border=torch.cat((labels[0],labels[-1],labels[1:-1,0],labels[1:-1,-1]))
        counts=torch.bincount(border,minlength=2)
        if counts[0]==counts[1]:
            raise DegenerateCase('Ambiguous cluster polarity at border')
        foreground=(labels!=counts.argmax()).to(dtype=torch.float32)
        resized=F.interpolate(foreground[None,None],size=output_size,mode='nearest')[0,0]
        return resized.detach().cpu().numpy()

    if isinstance(features,torch.Tensor):
        features=features.detach().cpu().numpy()
    features=np.asarray(features,dtype=np.float64)
    if features.ndim!=3 or not np.isfinite(features).all() or min(features.shape[:2])<2:
        raise ValueError('Finite HWC feature grid required')
    flat=features.reshape(-1,features.shape[-1])
    if np.unique(flat,axis=0).shape[0]<2: raise DegenerateCase('Constant SSL feature grid')
    labels=KMeans(n_clusters=2,n_init=n_init,random_state=seed).fit_predict(flat).reshape(features.shape[:2])
    border=np.concatenate((labels[0],labels[-1],labels[1:-1,0],labels[1:-1,-1]))
    counts=np.bincount(border,minlength=2)
    if counts[0]==counts[1]: raise DegenerateCase('Ambiguous cluster polarity at border')
    foreground=(labels!=int(np.argmax(counts))).astype(np.float32)
    return F.interpolate(torch.from_numpy(foreground)[None,None],size=output_size,mode='nearest')[0,0].numpy()


def gradcampp_energy(activations, output_size):
    """Positive-gradient-power GradCAM++ with class-agnostic SSL energy target.

    The paper does not specify a classifier target for an SSL backbone. Choosing
    mean squared feature energy is OUR adaptation, not an inferred diagnosis.
    """
    if activations.ndim!=4 or not activations.requires_grad or not torch.isfinite(activations).all():
        raise ValueError('Finite differentiable BCHW activations required')
    energy=activations.square().mean((-3,-2,-1)).sum()
    grad=torch.autograd.grad(energy,activations,retain_graph=True)[0]
    square=grad.square(); cube=square*grad
    denominator=2*square+activations.sum((-2,-1),keepdim=True)*cube
    alpha=torch.where(square>0,square/denominator.clamp_min(1e-8),torch.zeros_like(square))
    weights=(alpha*grad.relu()).sum((-2,-1),keepdim=True)
    cam=(weights*activations).sum(1,keepdim=True).relu()
    cam=F.interpolate(cam,size=output_size,mode='bilinear',align_corners=False)
    low=cam.amin((-2,-1),keepdim=True); span=cam.amax((-2,-1),keepdim=True)-low
    if (span<=1e-12).any(): raise DegenerateCase('Weak or constant GradCAM++ energy map')
    return ((cam-low)/span).detach()


def four_sources(mocov3_conv1, mocov3_cam, mocov2_conv1, dino_final, output_size=(224,224), seed=42):
    cam=np.asarray(mocov3_cam,dtype=np.float32)
    if cam.shape!=output_size or not np.isfinite(cam).all() or ((cam<0)|(cam>1)).any():
        raise ValueError('Aligned foreground CAM in [0,1] required')
    return np.stack((cluster_foreground(mocov3_conv1,output_size,seed=seed),cam,
                     cluster_foreground(mocov2_conv1,output_size,seed=seed),
                     cluster_foreground(dino_final,output_size,seed=seed)))
