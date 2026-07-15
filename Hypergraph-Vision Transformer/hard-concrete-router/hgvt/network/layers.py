import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.cuda.amp as amp
from einops import rearrange, repeat
import math
import numpy as np
from functools import partial
from timm.models.layers import DropPath
from .common import RMSNorm, BatchNorm2d, layer_norm, cosine_similarity_loss

_ATTN_PRECISION = os.getenv('ATTN_PRECISION', 'fp32').lower()
_USE_XFORMERS = os.getenv('USE_XFORMERS', 'True').lower() in ['true', '1', 't', 'y', 'yes']
_NORMALIZE_QK = os.getenv('NORMALIZE_QK', 'True').lower() in ['true', '1', 't', 'y', 'yes']


try:
    import xformers
    import xformers.ops

    XFORMERS_IS_AVAILABLE = True
except:
    XFORMERS_IS_AVAILABLE = False
    _USE_XFORMERS = False
    print("no module 'xformers'. Processing without...")

# This provides a fallback if we are not setting ATTN precision to FP32
class NullContext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc_value, traceback):
        return False

precision_context = torch.amp.autocast(device_type="cuda", enabled=False) if _ATTN_PRECISION == "fp32" else NullContext()

# Simple Feed-Forward used for combined network (x=xadj)
class FFN_GEGLU(nn.Module):
    def __init__(self, dim, adj_dim = None, out_dim = None, mult=2.666, 
                 bias=False, drop_path=0.0, islast=False):
        super().__init__()
        # always ignore the adj_dim here
        # always ignore islast
        
        self.hidden_dim = int(mult*dim)
        if out_dim is None:
            out_dim = dim

        print(" :: Initializing FFN_GEGLU :: ")
        print(f"   - {dim} -> {self.hidden_dim} -> {out_dim}")
        
        self.proj_x = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.proj_gate = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.out = nn.Linear(self.hidden_dim, out_dim, bias=bias)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        
    def forward(self, x, nxull=None):
        h = self.proj_x(x)
        gate = F.gelu(self.proj_gate(x), approximate="tanh")
        x = self.out(h * gate)
        return self.drop_path(x)

# Split Feed-Forward for split features (x != xadj)
# the islast argument will disable the xadj output as it has no gradient path
class Split_FFN_GEGLU(nn.Module):
    def __init__(self, dim, adj_dim=None, out_dim = None, mult=2.666, 
                 bias=False, drop_path=0.0, islast=False):
        super().__init__()

        if adj_dim is None:
            adj_dim = dim

        self.hidden_dim = int(mult*(dim + adj_dim))
        if out_dim is None:
            out_dim = dim

        out_adj = adj_dim if not islast else None
        
        print(" :: Initializing Split_FFN_GEGLU :: ")
        print(f"   - {dim}+{adj_dim} -> {self.hidden_dim} -> {out_dim}+{out_adj}")
        
        self.proj_xf = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.proj_xa = nn.Linear(adj_dim, self.hidden_dim, bias=bias)
        self.proj_gatef = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.proj_gatea = nn.Linear(adj_dim, self.hidden_dim, bias=bias)
        self.outf = nn.Linear(self.hidden_dim, out_dim, bias=bias)
        self.outa = nn.Linear(self.hidden_dim, adj_dim, bias=bias) if not islast else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        
    def forward(self, xf, xa):
        hf = self.proj_xf(xf)
        ha = self.proj_xa(xa)
        gatef = F.gelu(self.proj_gatef(xf), approximate="tanh")
        gatea = F.gelu(self.proj_gatea(xa), approximate="tanh")

        # the matrix operations are linearly seperable, therefore we can add them to combine
        h = (hf + ha)*(gatef + gatea)
        
        xf = self.outf(h)
        xa = self.outa(h)
        return self.drop_path(xf), self.drop_path(xa)


# aggregate nodes to edges using attention
class MHEAgg(nn.Module):
    def __init__(self, dim, heads, head_dim, bind_qkv = False, drop_path=0.0, 
                 use_xformers=False, reorder_attn=True, combine_einsum=False,
                correct_mod=False):
        super().__init__()
        self.scale = head_dim**-0.5
        self.heads = heads
        self.head_dim = head_dim
        self.hidden_dim = heads*head_dim
        self.bind_qkv = bind_qkv
        self.use_xformers = use_xformers
        self.reorder_attn = reorder_attn
        self.combine_einsum = combine_einsum
        self.use_aep = False
        self.correct_mod = correct_mod

        self._SAVESTATE = False

        print(" :: Initializing MHEAgg :: ")
        print(f"   - heads={heads}, head_dim={head_dim}")
        print(f"   - bind_qkv={bind_qkv}, reorder_attn={reorder_attn}, correct_mod={correct_mod}")
        
        self.Q = nn.Linear(dim, self.hidden_dim, bias=False)
        self.K = nn.Linear(dim, self.hidden_dim, bias=False)
        if not bind_qkv:
            self.V = nn.Linear(dim, self.hidden_dim, bias=False)
        else:
            self.V = self.K
        
        if (heads != 1) or (self.hidden_dim != dim):
            self.to_out = nn.Linear(self.hidden_dim, dim, bias=False)
        else:
            self.to_out = nn.Identity()

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def enable_save(self, enable):
        self._SAVESTATE = enable

        try:
            del self._tensor
        except:
            pass

    def forward(self, nodes, edges, adj, ae_mask_p):
        # expect shape B,S,C

        # project K and V
        q = self.Q(edges)
        k = self.K(nodes)
        v = self.V(nodes)
        

        # now split into heads and apply a layer norm
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads).contiguous(), (q, k, v))

        # normalize the QK vectors if enabled
        if _NORMALIZE_QK:
            q = layer_norm(q, eps=1e-6)
            k = layer_norm(k, eps=1e-6)

        # cast the QKV if set to fp32
        if _ATTN_PRECISION =="fp32":
            q = q.float()
            k = k.float()
            v = v.float()
            adj = adj.float()
        else:
            q = q.to(nodes.dtype)
            k = k.to(nodes.dtype)
            v = v.to(nodes.dtype)
            #adj = adj.to(nodes.dtype)
        
        # add the head dim
        adj = adj.unsqueeze(1)
        ae_mask_p = ae_mask_p.unsqueeze(1)

        with precision_context:
            if _USE_XFORMERS and self.use_xformers:
                assert False, "Xformers not implemented"
            else:
                # compute the attention
                # K is of shape *,N,C
                # Q is of shape *,E,C
                if not self.reorder_attn:

                    # compute the attention as *,N,E with soft adj *,N,E
                    #attn = torch.einsum('...ij,...kj,...ik -> ...ik', k, q, adj)*self.scale
            
                    # apply the aggregate mask
                    # edges pull from all nodes
                    # hidden_edges only pull from hidden_nodes
                    # ae_mask_p:
                    #                 edges  hidden_edges
                    #        nodes |   0         1         |
                    # hidden_nodes |   0         0         |  
                    
                    # apply the mask offset
                    #attn = attn + (ae_mask_p)

                    # fuse the attention scale operation
                    if not self.correct_mod:
                        attn = torch.einsum('...ij,...kj,...ik -> ...ik', k, q, adj).mul_(self.scale).add_(ae_mask_p)
                    else:
                        # need to compute the logits independently
                        logits = torch.einsum('...ij,...kj -> ...ik', k, q).mul_(self.scale)
                        rescaled_adj = 2.0 * (adj - 0.5)
                        sign_logits = torch.sign(logits)
                        sign_adj = torch.sign(rescaled_adj)
                        flip_mult = torch.clip((sign_adj + sign_logits + 1).detach(), -1, 1)
                        attn = torch.einsum('...ik,...ik,...ik -> ...ik', logits, rescaled_adj, flip_mult).add_(ae_mask_p)
                    
                    # apply the softmax
                    # attn is of shape *,N,E - want to reduce over N
                    # always do softmax in FP32 - this is reundant under autocast
                    sims = attn.softmax(dim=-2) # B, nodes, edges      
                    #sims = sims.to(attn.dtype)
            
                    # apply the value matmul
                    # v is of shape *,N,C
                    # sims is of shape *,N,E - want to combine over N
                    # produce: *,E,C
                    out = torch.einsum('...ik,...ij -> ...kj', sims, v)
                else:
                    # we want to transpose the output to *,E,N
                    # which can be done by swapping q and k, but also transposing adj
                    # compute the attention as *,E,N with soft adj *,N,E
                    #attn = torch.einsum('...kj,...ij,...ik -> ...ki', q, k, adj)*self.scale

                    # apply the mask offset, have to transpose E and N again
                    # note that precomputing ae_mask_p.t() leads to excess CPU overhead and slows steps
                    # it results in a minor kernel speedup, but the CPU overhead is a killer
                    #attn = attn + (ae_mask_p.transpose(-1,-2)) 

                    # fuse the attention scale operation
                    if not self.correct_mod:
                        attn = torch.einsum('...kj,...ij,...ik -> ...ki', q, k, adj).mul_(self.scale).add_(ae_mask_p.transpose(-1,-2))
                    else:
                        # need to compute the logits independently
                        logits = torch.einsum('...kj,...ij -> ...ki', q, k).mul_(self.scale)
                        rescaled_adj = 2.0 * (adj.transpose(-1,-2) - 0.5)
                        sign_logits = torch.sign(logits)
                        sign_adj = torch.sign(rescaled_adj)
                        flip_mult = torch.clip((sign_adj + sign_logits + 1).detach(), -1, 1)
                        attn = torch.einsum('...ik,...ik,...ik -> ...ik', logits, rescaled_adj, flip_mult).add_(ae_mask_p.transpose(-1,-2))

                    # apply the softmax
                    # attn is of shape *,E,N - want to reduce over N
                    # always do softmax in FP32 - this is reundant under autocast
                    sims = attn.softmax(dim=-1) # B, edges, nodes
                    #sims = sims.to(attn.dtype)
            
                    # apply the value matmul
                    # v is of shape *,N,C
                    # sims is of shape *,E,N - want to combine over N
                    # produce: *,E,C
                    out = torch.einsum('...ki,...ij -> ...kj', sims, v)
                    
    
                if self._SAVESTATE:
                    self._tensor = sims

        # remap into edges
        out_ = rearrange(out.to(nodes.dtype), 'b h n d -> b n (h d)')
        out_ = self.to_out(out_)

        return self.drop_path(out_)


# distribute edges to nodes using attention
class MHEDist(nn.Module):
    def __init__(self, dim, heads, head_dim, bind_qkv=False, drop_path=0.0, 
                 use_xformers=False, combine_einsum=False, correct_mod=False):
        super().__init__()
        self.scale = head_dim**-0.5
        self.heads = heads
        self.head_dim = head_dim
        self.hidden_dim = heads*head_dim
        self.bind_qkv = bind_qkv
        self.use_xformers = use_xformers
        self.combine_einsum = combine_einsum
        self.correct_mod = correct_mod

        self._SAVESTATE = False

        print(" :: Initializing MHEDist :: ")
        print(f"   - heads={heads}, head_dim={head_dim}")
        print(f"   - bind_qkv={bind_qkv}, combine_einsum={combine_einsum}, correct_mod={correct_mod}")

        self.Q = nn.Linear(dim, self.hidden_dim, bias=False)
        self.K = nn.Linear(dim, self.hidden_dim, bias=False)
        self.null_k = nn.Parameter(torch.randn(1,1,self.hidden_dim))
        if not bind_qkv:
            self.V = nn.Linear(dim, self.hidden_dim, bias=False)
            self.null_v = nn.Parameter(torch.randn(1,1,self.hidden_dim))
        else:
            self.V = self.K
            self.null_v = self.null_k
        
        if (heads != 1) or (self.hidden_dim != dim):
            self.to_out = nn.Linear(self.hidden_dim, dim, bias=False)
        else:
            self.to_out = nn.Identity()

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def enable_save(self, enable):
        self._SAVESTATE = enable

        try:
            del self._tensor
        except:
            pass

    
    def forward(self, nodes, edges, adj, ae_mask_p):
        # expect shape B,S,C
        B = nodes.shape[0]
        N = nodes.shape[1]
        E = nodes.shape[1]

        # project K and V
        q = self.Q(nodes)
        k = torch.cat([self.K(edges), self.null_k.expand(B,-1,-1)], dim=1)
        v = torch.cat([self.V(edges), self.null_v.expand(B,-1,-1)], dim=1)
        
        # ae_mask_p is of shape B,N,E
        # add 0s to the mask for the null value, but add 1.0 to the adj for the null value
        ae_mask_p = torch.cat([ae_mask_p, torch.zeros(1,N,1).to(nodes.device)], dim=-1)
        adj = torch.cat([adj, torch.zeros(B,N,1).to(nodes.device)], dim=-1)

        # add the head dim
        adj = adj.unsqueeze(1)
        ae_mask_p = ae_mask_p.unsqueeze(1)
        

        # now split into heads
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads).contiguous(), (q, k, v))

        # normalize the QK vectors if enabled
        if _NORMALIZE_QK:
            q = layer_norm(q, eps=1e-6)
            k = layer_norm(k, eps=1e-6)

        # cast the QKV if set to fp32
        if _ATTN_PRECISION =="fp32":
            q = q.float()
            k = k.float()
            v = v.float()
            adj = adj.float()
        else:
            q = q.to(nodes.dtype)
            k = k.to(nodes.dtype)
            v = v.to(nodes.dtype)
            #adj = adj.to(nodes.dtype)
            
        with precision_context:
            if _USE_XFORMERS and self.use_xformers:
                assert False, "Xformers not implemented"
            else:
                # compute the attention
                # Q is of shape *,N,C
                # K is of shape *,E,C
                # compute the attention as *,N,E with soft adj *,N,E
                #attn = torch.einsum('...ij,...kj,...ik -> ...ik', q, k, adj)*self.scale
                
                # apply the aggregate mask
                # nodes pull from edges
                # hidden_nodes pulls from all
                # both pull from null
                #
                # ae_mask_p:
                #                 edges  hidden_edges  null 
                #        nodes |   0         1          0  |
                # hidden_nodes |   0         0          0  |  
                #attn = attn + (ae_mask_p)

                # fuse the attention scale operation
                if not self.correct_mod:
                    attn = torch.einsum('...ij,...kj,...ik -> ...ik', q, k, adj).mul_(self.scale).add_(ae_mask_p)
                else:
                    # need to compute the logits independently
                    logits = torch.einsum('...ij,...kj -> ...ik', q, k).mul_(self.scale)
                    rescaled_adj = 2.0 * (adj - 0.5)
                    sign_logits = torch.sign(logits)
                    sign_adj = torch.sign(rescaled_adj)
                    flip_mult = torch.clip((sign_adj + sign_logits + 1).detach(), -1, 1)
                    attn = torch.einsum('...ik,...ik,...ik -> ...ik', logits, rescaled_adj, flip_mult).add_(ae_mask_p)
                
                # apply the softmax
                # attn is of shape *,N,E - want to reduce over E
                # always do softmax in FP32 - this is reundant under autocast
                sims = attn.softmax(dim=-1) # B, nodes, edges
                #sims = sims.to(nodes.dtype)
        
                # apply the value matmul
                # v is of shape *,E,C
                # sims is of shape *,N,E - want to combine over E
                # produce: *,N,C
                #print(f"{sims.dtype=}, {v.dtype=}")
                out = torch.einsum('...ki,...ij -> ...kj', sims, v)
    
                if self._SAVESTATE:
                    self._tensor = sims

        # convert back to node type
        # remap into nodes
        out_ = rearrange(out.to(nodes.dtype), 'b h n d -> b n (h d)')
        out_ = self.to_out(out_)
        
        #print(f"{out_.dtype=}")
        return self.drop_path(out_)

# compute self-attention among the nodes in the hyper-edge
class MHHESA(nn.Module):
    def __init__(self, dim, heads, head_dim, bind_qkv=False, drop_path=0.0, use_xformers=True):
        super().__init__()
        self.scale = head_dim**-0.5
        self.heads = heads
        self.head_dim = head_dim
        self.hidden_dim = heads*head_dim
        self.bind_qkv = bind_qkv
        self.use_xformers = use_xformers

        self._SAVESTATE = False

        print(" :: Initializing MHHESA :: ")
        print(f"   - heads={heads}, head_dim={head_dim}, ")
        print(f"   - bind_qkv={bind_qkv}, use_xformers={use_xformers}")

        self.Q = nn.Linear(dim, self.hidden_dim, bias=False)
        if not bind_qkv:
            self.K = nn.Linear(dim, self.hidden_dim, bias=False)
            self.V = nn.Linear(dim, self.hidden_dim, bias=False)
        else:
            self.K = self.Q
            self.V = self.Q

        if (heads != 1) or (self.hidden_dim != dim):
            self.to_out = nn.Linear(self.hidden_dim, dim, bias=False)
        else:
            self.to_out = nn.Identity()

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def enable_save(self, enable):
        self._SAVESTATE = enable

        try:
            del self._tensor
            del self._gmask
        except:
            pass

    
    def compute_shared_mask(self, adjthr):
        
        # Step 1: Expand group matrix to compare each token's groups with every other token's
        group_matrix_expanded = repeat(adjthr, 'b n k -> b n 1 k')  # Shape: [B, N, 1, K]
        group_matrix_t_expanded = repeat(adjthr, 'b n k -> b 1 n k')  # Shape: [B, 1, N, K]

        # Step 2: Determine shared groups between tokens
        shared_groups = (group_matrix_expanded * group_matrix_t_expanded).sum(dim=-1)  # Shape: [B, N, N]
        shared_group_mask = shared_groups > 0  # Shape: [B, N, N], True where tokens share a group

        if self._SAVESTATE:
            self._gmask = shared_group_mask
        
        # convert to float and invert 0=attend, 1=no-attend
        return 1.0 - shared_group_mask.to(adjthr.dtype) # shape: B,N,N

    def compute_shared_mask_opt(self, adjthr):

        # adjthr is now adj, such that 0=no-member, 1=member
        # compute the optimized shared group mask
        # Einsum to calculate shared groups of A*(A)^T
        # this is unbounded above, but we only care about 0 and > 0, where >0 means to attend
        shared_group_mask = torch.einsum('bnk,bmk->bnm', adjthr, adjthr).gt(0).to(adjthr.dtype)

        if self._SAVESTATE:
            self._gmask = shared_group_mask

        # convert to float and invert 0=attend, 1=no-attend
        return 1.0 - shared_group_mask

    
    def forward(self, nodes, adjthr):
        # expect nodes of shape B,S,C
        B,N,C = nodes.shape

        # adjthr is of shape B,N,E

        # project Q, K and V
        q = self.Q(nodes)
        k = self.K(nodes)
        v = self.V(nodes)

        # compute the group attention mask and add the head dim
        #shared_mask = self.compute_shared_mask(adjthr).contiguous().unsqueeze(1)
        shared_mask = self.compute_shared_mask_opt(adjthr).contiguous().unsqueeze(1)

        # prescale the shared_mask, where we expect the mask to be 0=attend, 1=no-attend
        shared_mask = shared_mask.mul_(-1.0e9)
        
        # now split into heads and apply a layer norm
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads).contiguous(), (q, k, v))

        # normalize the QK vectors if enabled
        if _NORMALIZE_QK:
            q = layer_norm(q, eps=1e-6)
            k = layer_norm(k, eps=1e-6)

        # cast the QKV if set to fp32
        if _ATTN_PRECISION =="fp32":
            q = q.float()
            k = k.float()
            v = v.float()
            shared_mask = shared_mask.float()
        else:
            q = q.to(nodes.dtype)
            k = k.to(nodes.dtype)
            v = v.to(nodes.dtype)
            #shared_mask = shared_mask.to(nodes.dtype)
            
        # we want to compute Ex NxN self attentions, where each SA mask_i is given by shared_mask[:,i]

        with precision_context:
            if _USE_XFORMERS and self.use_xformers:
                attn_bias = shared_mask.repeat(1,self.heads,1,1)
                q, k, v, attn_bias = map(lambda t: rearrange(t, 'b h n d -> (b h) n d', h=self.heads), (q, k, v, attn_bias))
                
                with torch.amp.autocast(device_type="cuda", enabled=False): # have to do xformers in FP32 unless using an A100
                    out = xformers.ops.memory_efficient_attention(
                        q.float(), k.float(), v.float(), attn_bias=attn_bias.float(), op=None
                    )
                out = rearrange(out.to(q.dtype), '(b h) n d -> b h n d', h=self.heads)
                
            else:
                # compute the attention
                # Q is of shape *,N,C
                # K is of shape *,N,C
                # compute the attention as *,N,N
                #attn = torch.einsum('...ij,...kj -> ...ik', q, k)*self.scale
        
                # apply the offset based on the attention mask
                #attn = attn + (shared_mask)

                # fuse the attention scale operation
                attn = torch.einsum('...ij,...kj -> ...ik', q, k).mul_(self.scale).add_(shared_mask)
                
                # apply the softmax
                # attn is of shape *,N,N - want to reduce over the last N
                # always do softmax in FP32 - this is reundant under autocast
                sims = attn.softmax(dim=-1) # B, N, N
                #sims = sims.to(attn.dtype)
        
                # apply the value matmul
                # v is of shape *,N,C
                # sims is of shape *,N,N - want to combine over last N
                # produce: *,N,C
                out = torch.einsum('...ki,...ij -> ...kj', sims, v)
    
                if self._SAVESTATE:
                    self._tensor = sims

        # remap into nodes
        out_ = rearrange(out.to(nodes.dtype), 'b h n d -> b n (h d)')
        out_ = self.to_out(out_)
        
        return self.drop_path(out_)

class PatchExtractor(nn.Module):
    def __init__(self, in_features, out_features, patch_size, adj_dim=None, split_mode=True, div_hdim=1):
        super(PatchExtractor, self).__init__()
        self.split_mode = split_mode
        self.patch_size = patch_size
        self.M = self.split_mode+1
        # ignore div_hdim here
        if (adj_dim is not None) and split_mode:
            self.M = 1
            split_mode = False
            out_features = out_features + adj_dim

        print(f"Using ViT patch embeddings for {patch_size=}")
        
        # 4x4 kernel to extract patches
        self.proj = nn.Conv2d(in_features,out_features*(1+split_mode), kernel_size=patch_size, stride=patch_size, padding=0, bias=True)

    def init_weights(self):
        # initialize the patch embedder like a linear layer instead of conv2d
        w = self.proj.weight.data
        # all of the linear layers are using trunc_normal rather than xavier
        #nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.trunc_normal_(w.view([w.shape[0], -1]), mean=0.0, std=0.02)
        nn.init.constant_(self.proj.bias, 0)
        
    def forward(self, x):
        # x: [Batch, Channels, Height, Width]
        patches = self.proj(x)  # [Batch, Channels, Patches_Height, Patches_Width]
        patches = rearrange(patches, 'B (M C) H W -> M B (H W) C', M=self.M) # batch, mode-split, patches, channels
        return patches.contiguous()

# create a VIG stem
class ViGStem(nn.Module):
    """ Image to Visual Word Embedding
    Overlap: https://arxiv.org/pdf/2106.13797.pdf
    """
    def __init__(self, in_features, out_features, patch_size, adj_dim=None, split_mode=True, div_hdim=1):
        super().__init__()
        self.split_mode = split_mode
        self.M = self.split_mode+1
        self.patch_size = patch_size
        levels = int(math.log2(patch_size // 2))
        scalef = 2**(levels)

        if (adj_dim is not None) and split_mode:
            self.M = 1
            split_mode = False
            out_features = out_features + adj_dim

        print(f"Using ViGStem patcher for {patch_size=} with {levels=}")
        
        # build the input block - always exists
        layer_out = int((out_features//scalef)/div_hdim)
        self.proj_in = nn.Sequential(
            nn.Conv2d(in_features, layer_out, 3, stride=2, padding=1),
            BatchNorm2d(layer_out),
            nn.GELU(approximate='tanh')
        )

        # build the downsample blocks
        layer_in = layer_out
        down_sample = []
        for i in range(levels):
            layer_out = layer_in*2
                
            down_sample +=[
                nn.Conv2d(layer_in, layer_out, 3, stride=2, padding=1),
                BatchNorm2d(layer_out),
                nn.GELU(approximate='tanh'),
                ]
            layer_in = layer_out

        self.down_net = nn.Identity() if not down_sample else nn.Sequential(*down_sample)

        # check for proper scaling
        assert int(layer_in*div_hdim) == out_features, f"downsample {layer_in} and proj_out {out_features} don't match"
        
        # build the output block
        self.proj_out = nn.Sequential(
            nn.Conv2d(layer_in, out_features*(1+split_mode), 3, stride=1, padding=1),
            BatchNorm2d(out_features*(1+split_mode)),
        )

    def init_weights(self):
        # define the conv2d initializer
        def _init_fcn(module):
            if isinstance(module, nn.Conv2d):
                torch.nn.init.kaiming_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # apply to the module
        self.apply(_init_fcn)

    def forward(self, x):
        x = self.proj_in(x)
        x = self.down_net(x)
        x = self.proj_out(x)
        # rearrange the patches for the transformer
        x = rearrange(x, 'B (M C) H W -> M B (H W) C', M=self.M) # batch, mode-split, patches, channels
        return x.contiguous()

