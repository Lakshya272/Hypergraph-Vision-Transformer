import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from abc import abstractmethod
from math import sqrt, pi, log
from torch import einsum
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


# --------------------------------------------------------
# 2D sine-cosine position embedding, based on
# MaE: https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py 
# which derives from
# MoCo v3: https://github.com/facebookresearch/moco-v3
# Both are CC-A-NC
# --------------------------------------------------------

class MaeEmbeddings:
    @staticmethod
    def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
        """
        grid_size: int of the grid height and width
        return:
        pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
        """
        grid_h = np.arange(grid_size, dtype=np.float32)
        grid_w = np.arange(grid_size, dtype=np.float32)
        grid = np.meshgrid(grid_w, grid_h)  # here w goes first
        grid = np.stack(grid, axis=0)
    
        grid = grid.reshape([2, 1, grid_size, grid_size])
        pos_embed = MaeEmbeddings.get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
        if cls_token and extra_tokens > 0:
            pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
        return pos_embed

    @staticmethod
    def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
        assert embed_dim % 2 == 0
    
        # use half of dimensions to encode grid_h
        emb_h = MaeEmbeddings.get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
        emb_w = MaeEmbeddings.get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)
    
        emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
        return emb
    
    @staticmethod
    def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
        """
        embed_dim: output dimension for each position
        pos: a list of positions to be encoded: size (M,)
        out: (M, D)
        """
        assert embed_dim % 2 == 0
        omega = np.arange(embed_dim // 2, dtype=np.float64)
        omega /= embed_dim / 2.
        omega = 1. / 10000**omega  # (D/2,)
    
        pos = pos.reshape(-1)  # (M,)
        out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product
    
        emb_sin = np.sin(out) # (M, D/2)
        emb_cos = np.cos(out) # (M, D/2)
    
        emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
        return emb
