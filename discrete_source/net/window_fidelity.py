"""Local Gaussian visual-information fidelity for the regional exposure feasibility check."""
import torch
from torch.nn import functional as F


def information(source_pair, fused):
    # In gray levels (visual-channel variance 2); valid Gaussian filtering
    # and decimation follow the four-scale Sheikh/Bovik reference evaluator.
    ref = source_pair.unsqueeze(1)
    dist = fused.reshape(1,1,*fused.shape).expand_as(ref)
    numerator = ref.new_zeros(2)
    denominator = ref.new_zeros(2)
    for scale in range(4):
        size = 2**(4-scale)+1
        required = 3*size-2 if scale else size
        if min(ref.shape[-2:]) < required:
            break
        t = torch.arange(size,dtype=ref.dtype,device=ref.device)-size//2
        kernel = (-.5*(t/(size/5))**2).exp()
        kernel = kernel/kernel.sum()
        def smooth(x):
            return F.conv2d(F.conv2d(x,kernel.view(1,1,1,-1)),kernel.view(1,1,-1,1))
        if scale:
            ref = smooth(ref)[:,:,::2,::2]
            dist = smooth(dist)[:,:,::2,::2]
        rv, fy, rr, ff, rf = smooth(torch.cat((ref,dist,ref.square(),dist.square(),ref*dist))).chunk(5)
        var = (rr-rv.square()).clamp_min(0)
        var_y = (ff-fy.square()).clamp_min(0)
        cov = rf-rv*fy
        gain = (cov/(var+1e-10)).clamp_min(0)
        power = gain.square()*var
        noise = (var_y-gain*cov).clamp_min(1e-10)
        numerator = numerator + (power/(noise+2)).log1p().sum((1,2,3))
        denominator = denominator + (var/2).log1p().sum((1,2,3))
    return numerator / denominator.clamp_min(1e-10)
