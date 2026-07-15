"""
Decoupled Semantic-Structural Stem (DSSS) — Gate 2 Only

Replaces the original ViGStem / Conv2D-BN-GELU stem. The original paper feeds
the same stem output into both X_V (semantic features) and X_V_adj (routing
features). These have opposing optimization objectives — the router wants
directional, normalized, spatially-contextual features; the semantic features
want rich, high-capacity representations. Separating them from layer 0 fixes this.

Design:
  Shared spatial encoder (4 Conv3x3 stride-2 layers): 3→24→48→96→128
  Feature head:    Conv1x1(128→d_f) → LayerNorm
  Adjacency head:  DepthwiseConv3x3(128, dil=2) → PointwiseConv1x1(128→d_a) → LayerNorm → L2-norm

The depthwise conv operates on the 10×10 spatial grid before flattening to 100 tokens.
The pointwise conv is CRITICAL: pure depthwise can't mix channels, and cosine similarity
sums over channels, so pure depthwise gives degenerate low-rank routing signal.

Note: For Gate 2 (stem only, no MHM), mask token support is removed for cleanliness.
The double-normalization (DSSS L2-norm + baseline block L2-norm) is harmless —
normalizing a unit vector again gives a unit vector.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class DSSSStem(nn.Module):
    """
    Decoupled Semantic-Structural Stem for Gate 2.

    Produces separate feature (X_V) and adjacency (X_V_adj) representations
    from the same shared spatial encoder.

    Args:
        d_f:          Feature dimension (hidden_dim, e.g. 128)
        d_a:          Adjacency dimension (adj_dim, e.g. 64)
    """

    def __init__(self, d_f, d_a):
        super().__init__()
        self.d_f = d_f
        self.d_a = d_a

        # ── Shared spatial encoder (4 layers, each stride-2) ──
        # Total downsampling: 2^4 = 16x (matches patch_size=16)
        self.shared_encoder = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(24),
            nn.GELU(approximate='tanh'),

            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.GELU(approximate='tanh'),

            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(96),
            nn.GELU(approximate='tanh'),

            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(approximate='tanh'),
        )
        # Output: [B, 128, H/16, W/16] = [B, 128, 10, 10] for 160×160 input

        # ── Feature head (for X_V) ──
        self.feat_head = nn.Sequential(
            nn.Conv2d(128, d_f, kernel_size=1, stride=1, padding=0),
        )
        self.feat_ln = nn.LayerNorm(d_f)

        # ── Adjacency head (for X_V_adj) ──
        # DepthwiseConv3x3 with dilation=2 for spatial context
        self.adj_dw_conv = nn.Conv2d(
            128, 128, kernel_size=3, stride=1, padding=2, dilation=2, groups=128
        )
        # PointwiseConv1x1 for channel mixing (CRITICAL — see docstring)
        self.adj_pw_conv = nn.Conv2d(128, d_a, kernel_size=1, stride=1, padding=0)
        self.adj_ln = nn.LayerNorm(d_a)

    def init_weights(self):
        """Initialize conv2d weights with Kaiming normal."""
        def _init_fcn(module):
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.shared_encoder.apply(_init_fcn)
        self.feat_head.apply(_init_fcn)
        self.adj_dw_conv.apply(_init_fcn)
        self.adj_pw_conv.apply(_init_fcn)

    def forward(self, x):
        """
        Args:
            x: [B, 3, H, W] input image

        Returns:
            X_V_img:     [B, N_iV, d_f]  — image vertex content features
            X_V_adj_img: [B, N_iV, d_a]  — image vertex adjacency features
        """
        # ── Shared spatial encoding ──
        shared = self.shared_encoder(x)  # [B, 128, H/16, W/16]

        # ── Feature head ──
        feat = self.feat_head(shared)  # [B, d_f, H_grid, W_grid]
        feat = rearrange(feat, 'B C H W -> B (H W) C')  # [B, N_iV, d_f]
        X_V_img = self.feat_ln(feat)

        # ── Adjacency head ──
        adj = self.adj_dw_conv(shared)  # [B, 128, H_grid, W_grid]
        adj = self.adj_pw_conv(adj)     # [B, d_a, H_grid, W_grid]
        adj = rearrange(adj, 'B C H W -> B (H W) C')  # [B, N_iV, d_a]
        X_V_adj_img = self.adj_ln(adj)

        # L2 normalize adjacency features
        X_V_adj_img = F.normalize(X_V_adj_img, p=2, dim=-1, eps=1e-8)

        return X_V_img, X_V_adj_img
