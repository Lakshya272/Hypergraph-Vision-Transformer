import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
import math
import numpy as np
from functools import partial
import torch.cuda.amp as amp

_USE_APEX = os.getenv('USE_APEX', 'False').lower() in ['true', '1', 't', 'y', 'yes']


if _USE_APEX:
    import apex
    class RMSNorm(apex.normalization.FusedRMSNorm):
        def __init__( self,
            normalized_shape,
            eps=1e-5,
            elementwise_affine=True,
        ):
            super().__init__(normalized_shape, eps, elementwise_affine)
            
            # add the attribute 
            self.bias = None

    LayerNorm = apex.normalization.FusedLayerNorm
    
    # this will only get called with weight=None
    def rms_norm(x, weight=None, eps=1e-5):
        return apex.normalization.fused_layer_norm.fused_rms_norm(x, (x.shape[-1],), eps)

    # this will only get called with weight=None
    def layer_norm(x, weight=None, eps=1e-5):
        return apex.normalization.fused_layer_norm.fused_layer_norm(x, (x.shape[-1],), eps)
else:

    def rms_norm(x, weight=None, eps=1e-5):
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        if weight is not None:
            return output * weight
        return output
    
    # this will only get called with weight=None
    def layer_norm(x, weight=None, eps=1e-5):
        return torch.nn.functional.layer_norm(x, (x.shape[-1],), eps=eps)
        
    class RMSNorm(torch.nn.Module):
    
        def __init__(
            self,
            normalized_shape,
            eps=1e-5,
            elementwise_affine=True,
            dtype=None,
            device=None,
        ):
            super().__init__()
            self.eps = eps
            if elementwise_affine:
                self.weight = torch.nn.Parameter(
                    torch.ones(normalized_shape, dtype=dtype, device=device))
            else:
                self.register_parameter('weight', None)
                
            # add the attribute    
            self.bias = None
    
        def forward(self, x):
            return rms_norm(x.float(), self.weight, self.eps).to(dtype=x.dtype)

    LayerNorm = torch.nn.LayerNorm


class BatchNorm2d(nn.BatchNorm2d):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__(num_features, eps, momentum, affine, track_running_stats)

    def forward(self, x):
        # Disable AMP autocast for the normalization operation
        with torch.amp.autocast(device_type="cuda", enabled=False):
            output = super().forward(x.float())
        return output.to(x.dtype)
    

# this block allows taking multiple arguments, but is just an identity
class IdentityBlock(nn.Identity):
    def __init__(self, *args, **kwargs):
        super(IdentityBlock, self).__init__()
    # use the identity forward 

# used for diversity loss
def cosine_similarity_loss(regs, mask, eps=1e-6, first_mean=True):

    # Normalize the embeddings to have unit length
    regs = F.normalize(regs, p=2, dim=-1, eps=1e-6)
    
    # Compute pairwise cosine similarity - combine the mask to zero out the diagonals
    sim = torch.einsum('...ed,...pd,...ep -> ...ep', regs, regs, mask)
    
    # Sum the off-diagonal terms to compute the loss
    # we have to take the absolute value to prevent to encourage orthogonal vectors instead of inverse vectors
    sim_loss = sim.abs().mean(dim=(-1,-2)).mul_(0.5)  # Divided by 2 because the matrix is symmetric

    if first_mean:
        sim_loss = sim_loss.mean(dim=0)
    return sim_loss

