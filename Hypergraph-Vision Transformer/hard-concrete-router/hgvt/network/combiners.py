import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
import math
import numpy as np
from functools import partial
from timm.loss import LabelSmoothingCrossEntropy
from timm.models.layers import DropPath

from .common import LayerNorm, RMSNorm, IdentityBlock

# Apply mean over all edge features ei
class MeanCombiner(nn.Module):
    # no arguments
    def __init__(self, *args, **kwargs):
        super(MeanCombiner, self).__init__()
        print(" :: Initializing MeanCombiner :: ")

        # consume the expected input for accessing
        # module.out_dim
        self.out_dim = kwargs.get('dim', None)

    def forward(self, xi, ei, inf_topk=None):
        # uses edges, rather than virtices (xi)
        
        # set default outputs
        expert_index = None
        router_probs = None
        aux_loss = 0.0

        # apply the mean pooling
        combined_output = torch.mean(ei, dim=1, keepdim=True) 

        return combined_output, expert_index, router_probs, aux_loss

# apply channel-wise max over all edge features ei
class MaxCombiner(nn.Module):
    # no arguments
    def __init__(self, *args, **kwargs):
        super(MaxCombiner, self).__init__()
        print(" :: Initializing MaxCombiner :: ")

        # consume the expected input for accessing
        # module.out_dim
        self.out_dim = kwargs.get('dim', None)
        

    def forward(self, xi, ei, inf_topk=None):
        # uses edges, rather than virtices (xi)
        
        # set default outputs
        expert_index = None
        router_probs = None
        aux_loss = 0.0

        # apply the max pooling
        combined_output, _ = torch.max(ei, dim=1, keepdim=True) 

        return combined_output, expert_index, router_probs, aux_loss

# apply mean over all image features xi
class ImageCombiner(nn.Module):
    # no arguments
    def __init__(self, *args, **kwargs):
        super(ImageCombiner, self).__init__()
        print(" :: Initializing ImageCombiner :: ")

        # consume the expected input for accessing
        # module.out_dim
        self.out_dim = kwargs.get('dim', None)

    def forward(self, xi, ei, inf_topk=None):
        # uses virtices (xi), rather than edges
        
        # set default outputs
        expert_index = None
        router_probs = None
        aux_loss = 0.0

        # apply the the adaptive pooling (mean) over image nodes
        combined_output = xi.mean(dim=-2, keepdim=True)

        return combined_output, expert_index, router_probs, aux_loss
    
# apply expert routing to edge features ei
class ExpertCombiner(nn.Module):
    def __init__(self, 
                dim,                     # input dim for the confidence network 
                num_experts=4,           # number of total experts (edges)
                top_k=2,                 # how many experts to route
                noise_level=1e-3,        # noise to inject to confidence while training
                ce_weight=0.0,           # loss weight for confidence CE loss
                label_smoothing=0.1,     # label smoothing amount for CE loss
                use_gate=False, 
                use_norm=True, 
                dropout=0.0
                ):
        super(ExpertCombiner, self).__init__()

        print(" :: Initializing ExpertCombiner :: ")
        print(f"   - num_experts={num_experts}, use_gate={use_gate}, top_k={top_k}")
        print(f"   - noise_level={noise_level}, ce_weight={ce_weight}, dropout={dropout}")
        
        self.dim = dim
        self.use_gate = use_gate
        self.num_experts = num_experts
        self.top_k = top_k
        self.noise_level = noise_level
        self.ce_weight = ce_weight
        
        # this is for allowing module.out_dim access
        self.out_dim = dim


        # --- confidence network ---
        # 1. Input normalization
        self.router_norm = RMSNorm(dim, elementwise_affine=True, eps=1e-6) if use_norm else nn.Identity()
        # 2. Shared input projection (if use_gate = True) else Identity
        self.proj_in = nn.Sequential(nn.Linear(dim,dim), nn.GELU(approximate="tanh")) if use_gate else nn.Identity()
        # 3. Dropout features to improve confidence robustness
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        # 4. The per-expert confidence prediction networks
        self.score_projectors = nn.ModuleList([nn.Linear(dim, 1) for _ in range(num_experts)])

        # the expert routing CE loss function to improve confidence
        self.ce_loss = LabelSmoothingCrossEntropy(smoothing=label_smoothing)

    # Based on the JAX code from Switch Transformer arxiv:2101.03961
    def density_balanced_loss(self, router_probs, expert_mask):
        # router_probs [batch_size, num_experts] is the probability assigned for
        # each expert per token. expert_mask [batch_size, num_experts] contains
        # the expert with the highest router probability in one−hot format.
        
        # we want to apply the mean over the batch dim too since that will be a smoother representation
        dims = len(expert_mask.shape)
        dim_to_mean = tuple(range(dims-1)) 
        num_experts = expert_mask.shape[-1]

        # Get the fraction of tokens routed to each expert.
        # density is a vector of length num experts that sums to 1.
        # Have to divide by top-k to normalize the density
        density = torch.mean(expert_mask.float(), dim=dim_to_mean) / self.top_k

        # don't actually have to sum if we expect the expert_mask is the one_hot representation
        # Get fraction of probability mass assigned to each expert from the router
        # across all tokens. density_proxy is a vector of length num experts that sums to 1.
        density_proxy = torch.mean(router_probs, dim=dim_to_mean)

        # Want both vectors to have uniform allocation (1/num experts) across all
        # num_expert elements. The two vectors will be pushed towards uniform allocation
        # when the dot product is minimized.
        # apply the mean over the expert dim - this results in a tensor of shape (,)
        loss = torch.mean(density_proxy * density, dim=-1) * (num_experts ** 2)

        # note that the ideal loss term will be 1.0, not 0
        # subtract 1.0 to sent toward 0.0 - note that loss is bounded between [1.0, num_experts]
        # NOTE: this is a fudge. There are some cases where this assumption fails and results in loss < 0
        return loss - 1.0
    
    def forward(self, xi, ei, inf_topk=None):
        # uses edges, rather than virtices (xi)
        
        # input shape is B,N,C
        batch_size, _, channel_dim = ei.shape
        router_logits = []

        # apply a stopgrad to the inputs for routing
        # - we only care about predicting confidence scores given the input features
        xd = self.router_norm(ei.detach())
        xd = self.proj_in(xd)
        xd = self.dropout(xd)
        
        # Compute a score for each expert
        for i in range(self.num_experts):
            expert_input = xd[:, i, :]
            score = self.score_projectors[i](expert_input)
            router_logits.append(score)

        # Concatenate scores and add noise if training
        router_logits = torch.cat(router_logits, dim=1)
        if self.training:
            router_logits = router_logits + torch.randn_like(router_logits) * self.noise_level

        # apply softmax to normalize the scores
        router_probs = F.softmax(router_logits, dim=-1)

        # Compute top-k experts
        topk = inf_topk if inf_topk is not None else self.top_k
        expert_gate, expert_index = router_probs.topk(topk, dim=1, sorted=False)

        
        # scatter the top-k indicies along dim=1 (experts)
        expert_mask = torch.zeros_like(router_logits).scatter_(1, expert_index, 1.0)
        expert_gate = torch.zeros_like(router_probs).scatter_(1, expert_index, expert_gate.to(router_probs.dtype))


        # apply regularization losses
        if self.training:
            aux_loss = self.density_balanced_loss(router_probs, expert_mask)
                
            # pick the top-1 expert regardless - use the timm CE loss which works with torch.compile
            aux_loss += self.ce_weight * self.ce_loss(router_logits, expert_index[:,0])
        else:
            aux_loss = 0.0

        # Combine expert inputs based on the k-hot vector
        if self.training:
            combined_output = torch.bmm(router_probs.unsqueeze(1), ei)
        else:
            combined_output = torch.bmm(expert_mask.unsqueeze(1), ei)

        # return the combined output
        return combined_output, expert_index, router_probs, aux_loss

# Combine both image and expert pooling and concat the result
class DualCombiner(nn.Module):
    # no arguments
    def __init__(self, *args,             # positional args for the combiners
                expert=False,             # expert or mean edge combiner
                pre_norm=False,           # apply post-combiner norm in this layer rather than in the classifier head
                drop_path=0.0,            # apply drop-path on the image inputs to increase edge pooling robustness
                ln_norms=[False, False],  # use LN or RMS Norm for each combiner (Img, Edge)
                **kwargs                  # extra args for the combiners
                ):
        super(DualCombiner, self).__init__()
        print(" :: Initializing DualCombiner :: ")

        # consume the expected input for accessing
        # module.out_dim
        dim = kwargs.get('dim', None)
        self.out_dim = 2*dim

        # --- network flow ---
        # 1. Drop Path for the image nodes (xi)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        # 2. The combiners
        self.img_combiner = ImageCombiner(*args, **kwargs)
        edge_combiner = ExpertCombiner if expert else MeanCombiner
        self.edge_combiner = edge_combiner(*args, **kwargs)

        # 3. The output normalization (pre-norm to the classifier head)
        if not pre_norm:
            img_norm = IdentityBlock
            edge_norm = IdentityBlock
        else:
            img_norm = LayerNorm if ln_norms[0] else RMSNorm
            edge_norm = LayerNorm if ln_norms[1] else RMSNorm

        self.img_norm = img_norm(dim, elementwise_affine=True, eps=1e-6)
        self.edge_norm = edge_norm(dim, elementwise_affine=True, eps=1e-6)
        

    def forward(self, xi, ei, inf_topk=None):

        # apply the drop_path to the image combiner, but always used edges
        xi = self.drop_path(xi)

        # fixup the topk to drop the image features during inference
        if (not self.training) and (inf_topk is not None) and (inf_topk < 0):
            inf_topk = abs(inf_topk)
            xi = xi*0 # simply setting to 0 has the best result
            # -- original version -- 
            #keep_prob = 0.1
            #random_tensor = xi.new_empty(xi.shape).bernoulli_(keep_prob)
            #random_tensor.div_(keep_prob)
            #xi = torch.randn_like(xi)
        
        # do the image pooling
        img_out, _, _, _ = self.img_combiner(xi=xi, ei=ei, inf_topk=inf_topk)
        img_out = self.img_norm(img_out)

        # do the edge pooling
        edge_out, expert_index, router_probs, aux_loss = self.edge_combiner(xi=xi, ei=ei, inf_topk=inf_topk)
        edge_out = self.edge_norm(edge_out)

        # combine them
        combined_output = torch.cat([img_out, edge_out], dim=-1)

        return combined_output, expert_index, router_probs, aux_loss
