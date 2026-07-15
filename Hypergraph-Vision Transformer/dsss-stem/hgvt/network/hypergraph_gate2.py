"""
HgVTNetGate2 — Subclass of HypergraphNet for Gate 2 (DSSS stem only).

Replaces the original ViGStem with the Decoupled Semantic-Structural Stem (DSSS).
Everything else (blocks, adjacency, attention, pooling) is identical to baseline.

The key interface difference: the vanilla ViGStem returns [M, B, HW, C] (features
and adjacency concatenated in the channel dim), while DSSS returns separate
(X_V_img, X_V_adj_img) tensors. We override forward() to handle this cleanly.
"""

import torch
import torch.nn as nn
import math
from einops import rearrange

from hgvt.network.hypergraph import HypergraphNet
from hgvt.network.common import cosine_similarity_loss
from hgvt.network.pos_embedding import MaeEmbeddings
from hgvt.adahgvt.dsss_stem import DSSSStem


class HgVTNetGate2(HypergraphNet):
    """
    HgVT network with DSSS stem replacing the original ViGStem.

    All blocks, adjacency computation, attention, and pooling are
    identical to the baseline HypergraphNet.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        d_f = kwargs.get('hidden_dim', 128)
        d_a = kwargs.get('adj_dim', 64)

        # Replace the vanilla stem with DSSS
        self.patcher = DSSSStem(d_f=d_f, d_a=d_a)

    def forward(self, x, inf_topk=None):
        """
        Forward pass with DSSS stem output handling.

        The DSSS stem returns (X_V_img, X_V_adj_img) instead of the
        vanilla [M, B, HW, C] format, so we handle the unpacking here.
        """
        B, _, HI, WI = x.shape

        # ── DSSS stem: separate feature and adjacency outputs ──
        X_V_img, X_V_adj_img = self.patcher(x)
        # X_V_img:     [B, N_iV, d_f]
        # X_V_adj_img: [B, N_iV, d_a]

        HW = X_V_img.shape[1]  # N_iV = 100

        if self._SAVESTATE:
            self._patchin = X_V_img

        # ── Add position embeddings to features ──
        if self.pe_use_interpolation:
            with torch.no_grad():
                pe = self.interpolate_pos_encoding(X_V_img, WI, HI)
                if self.ae_mask.shape[1] != HW + self.hnode_capacity:
                    ae_mask = torch.zeros(1, HW + self.hnode_capacity, self.tedge_capacity, device=X_V_img.device)
                    ae_mask[:, :HW, self.edge_capacity:] = 1
                    self.register_buffer('ae_mask', ae_mask)
                    self.register_buffer('ae_mask_p', ae_mask * -1e9)
                    if self.pe_latch_pe:
                        if hasattr(self, 'pos_embed'):
                            delattr(self, 'pos_embed')
                        self.register_buffer('pos_embed', pe)
        else:
            pe = self.pos_embed

        x_feat = X_V_img + pe.to(X_V_img.dtype)
        x_adj = X_V_adj_img  # already L2-normalized, no PE for adjacency

        # ── Virtual vertices with position embeddings ──
        if self.use_virtual_pemb:
            xi = self.hnodef + self.virtual_pembf[:, :self.hnode_capacity]
            ei = self.edgef + self.virtual_pembf[:, :self.tedge_capacity]
            if self.split_mode:
                xa_virt = self.hnodea + self.virtual_pemba[:, :self.hnode_capacity]
                ea = self.edgea + self.virtual_pemba[:, :self.tedge_capacity]
        else:
            xi = self.hnodef
            ei = self.edgef
            xa_virt = self.hnodea
            ea = self.edgea

        # Expand to batch dim
        xi = xi.expand(B, -1, -1).to(x_feat.dtype)
        ei = ei.expand(B, -1, -1).to(x_feat.dtype)

        if self.split_mode:
            xa_virt = xa_virt.expand(B, -1, -1).to(x_feat.dtype)
            ea = ea.expand(B, -1, -1).to(x_feat.dtype)
        else:
            xa_virt = None
            ea = None

        # ── Concat real and virtual vertices ──
        xf = torch.cat([x_feat, xi], dim=1).contiguous()
        if self.split_mode:
            xa = torch.cat([x_adj, xa_virt], dim=1).contiguous()

        ef = ei.contiguous()
        if self.split_mode:
            ea = ea.contiguous()

        # ── Initialize adj features with projection ──
        if self.shared_adjproj:
            xa = self.node_aproj(xfeat=xf, xadj=xa)
            ea = self.edge_aproj(xfeat=ef, xadj=ea)
        else:
            xa = self.blocks[0].node_aproj(xfeat=xf, xadj=xa)
            ea = self.blocks[0].edge_aproj(xfeat=ef, xadj=ea)

        if self._SAVESTATE:
            self._x = [(xf, xa)]
            self._ei = [(ef, ea)]

        # ── From here, IDENTICAL to baseline HypergraphNet.forward() ──
        total_layers = self.layer_count
        if self.repeat_n is not None:
            total_layers += self.repeat_n

        # Diversity loss
        if self.training and self.use_diversity_loss:
            sim_loss = 0.5 * cosine_similarity_loss(ef, self.diag_mask[:self.tedge_capacity, :self.tedge_capacity])
            sim_loss += 0.5 * cosine_similarity_loss(ea, self.diag_mask[:self.tedge_capacity, :self.tedge_capacity])
            diversity_loss = sim_loss

            sim_loss = 0.5 * cosine_similarity_loss(xf[:, HW:], self.diag_mask[:self.hnode_capacity, :self.hnode_capacity])
            sim_loss += 0.5 * cosine_similarity_loss(xa[:, HW:], self.diag_mask[:self.hnode_capacity, :self.hnode_capacity])
            diversity_loss = diversity_loss + sim_loss
            diversity_loss = diversity_loss * total_layers
        else:
            diversity_loss = 0.0

        population_loss = 0.0
        pop_mask = self.pop_mask.to(x_feat.dtype)

        # Iterate over all blocks
        for i, block in enumerate(self.blocks):
            skip_last = self.skip_last and (i == self.layer_count - 1)
            img_last = self.img_last and (i == self.layer_count - 1)
            skipa_last = self.skipa_last and (i == self.layer_count - 1)

            xf, xa, ef, ea, pl = block(nodef=xf, nodea=xa, edgef=ef, edgea=ea,
                                       ae_mask=self.ae_mask, ae_mask_p=self.ae_mask_p, pop_mask=pop_mask)

            if self.shared_adjproj:
                xa = self.node_aproj(xfeat=xf, xadj=xa)
                ea = self.edge_aproj(xfeat=ef, xadj=ea)
            elif i < (self.layer_count - 1):
                xa = self.blocks[i + 1].node_aproj(xfeat=xf, xadj=xa)
                ea = self.blocks[i + 1].edge_aproj(xfeat=ef, xadj=ea)
            elif self.repeat_n is not None:
                xa = self.blocks[-1].node_aproj(xfeat=xf, xadj=xa)
                ea = self.blocks[-1].edge_aproj(xfeat=ef, xadj=ea)
            else:
                xa = None
                ea = None

            population_loss = population_loss + pl

            if self._SAVESTATE:
                self._x.append((xf, xa))
                self._ei.append((ef, ea))

            if self.training and self.use_diversity_loss:
                sim_loss = 0.5 * cosine_similarity_loss(ef, self.diag_mask[:self.tedge_capacity, :self.tedge_capacity])
                if not (skip_last or img_last or skipa_last):
                    sim_loss += 0.5 * cosine_similarity_loss(ea, self.diag_mask[:self.tedge_capacity, :self.tedge_capacity])
                diversity_loss = diversity_loss + sim_loss

                if not (skip_last or img_last):
                    sim_loss = 0.5 * cosine_similarity_loss(xf[:, HW:], self.diag_mask[:self.hnode_capacity, :self.hnode_capacity])
                    if not skipa_last:
                        sim_loss += 0.5 * cosine_similarity_loss(xa[:, HW:], self.diag_mask[:self.hnode_capacity, :self.hnode_capacity])
                    diversity_loss = diversity_loss + sim_loss

        # Repeat blocks
        if self.repeat_n is not None:
            for i in range(self.repeat_n):
                skip_last = (not self.img_pool) and (i == self.repeat_n - 1)
                img_last = (self.img_pool or self.skipa_last) and (i == self.repeat_n - 1)
                xf, xa, ef, ea, pl = self.blocks[-1](nodef=xf, nodea=xa, edgef=ef, edgea=ea,
                                                     ae_mask=self.ae_mask, ae_mask_p=self.ae_mask_p, pop_mask=pop_mask)

                if self.shared_adjproj:
                    xa = self.node_aproj(xfeat=xf, xadj=xa)
                    ea = self.edge_aproj(xfeat=ef, xadj=ea)
                else:
                    xa = self.blocks[-1].node_aproj(xfeat=xf, xadj=xa)
                    ea = self.blocks[-1].edge_aproj(xfeat=ef, xadj=ea)

                population_loss = population_loss + pl

                if self._SAVESTATE:
                    self._x.append((xf, xa))
                    self._ei.append((ef, ea))

                if self.training and self.use_diversity_loss:
                    sim_loss = 0.5 * cosine_similarity_loss(ef, self.diag_mask[:self.tedge_capacity, :self.tedge_capacity])
                    if not (skip_last or img_last):
                        sim_loss += 0.5 * cosine_similarity_loss(ea, self.diag_mask[:self.tedge_capacity, :self.tedge_capacity])
                    diversity_loss = diversity_loss + sim_loss

                    if not (skip_last or img_last):
                        sim_loss = 0.5 * cosine_similarity_loss(xf[:, HW:], self.diag_mask[:self.hnode_capacity, :self.hnode_capacity])
                        sim_loss += 0.5 * cosine_similarity_loss(xa[:, HW:], self.diag_mask[:self.hnode_capacity, :self.hnode_capacity])
                        diversity_loss = diversity_loss + sim_loss

        # Normalize losses
        diversity_loss = diversity_loss / (2 * total_layers)
        population_loss = population_loss / total_layers

        # Pooling
        expert_loss = 0.0
        pooled_edge, khot, kscores, expert_loss = self.combiner(
            xf[:, :-self.hnode_capacity],
            ef[:, self.edge_capacity:], inf_topk=inf_topk)
        pooled_edge = pooled_edge.squeeze(1)

        if self._SAVESTATE or self._SAVEKHOT:
            self._pooled_edge = pooled_edge
            self._khot = khot
            self._kscores = kscores

        prediction = self.classifier_head(pooled_edge)

        if self._EVALFLOPS:
            return prediction

        return prediction, diversity_loss, population_loss, expert_loss
