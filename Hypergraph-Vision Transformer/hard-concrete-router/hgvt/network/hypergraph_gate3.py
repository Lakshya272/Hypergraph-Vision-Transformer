"""
HgVTNetGate3 — Subclass of HypergraphNet for Gate 3 (Hard-Concrete Router).

Replaces the fixed cosine-similarity adjacency (A = σ(4·cos)) with a learned
Hard-Concrete router that produces per-vertex top-K binary connectivity.

Changes vs baseline:
  1. Shared HardConcreteRouter created in HgVTNetGate3.__init__
  2. HyperGraphBlockGate3 overrides compute_adj_weights to call the router
  3. Population loss is computed from the router's binary counts
  4. Balance loss from the router is returned alongside pop_loss

Bug fixes applied:
  - k_per_vertex=4 (not 8) — keeps population loss target β=20.7 meaningful
  - pop_weight=0.1 in config — prevents pop loss from dominating
  - Reuses baseline MHEAgg/MHEDist (Hadamard masking) — no additive NaN risk
  - Null token: baseline MHEDist already uses torch.zeros null column — correct
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from hgvt.network.hypergraph import HypergraphNet, HyperGraphBlock, AdjProjector
from hgvt.network.common import cosine_similarity_loss
from hgvt.adahgvt.router import HardConcreteRouter


class HyperGraphBlockGate3(HyperGraphBlock):
    """
    HyperGraphBlock with router-based adjacency instead of cosine similarity.

    The router is shared across all blocks (passed via set_router).
    compute_adj_weights is overridden to call the router.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._router = None  # set by parent net
        self._last_bal_loss = 0.0  # stored for retrieval
        self._static_mask = None
        self._bal_loss_weight = 1.0

    def set_router(self, router):
        """Set the shared router reference."""
        self._router = router

    def forward(self, nodef, nodea, edgef, edgea, ae_mask, ae_mask_p, pop_mask):
        """Run the baseline block while exposing the hierarchy mask to the router."""
        self._static_mask = ae_mask
        try:
            return super().forward(nodef, nodea, edgef, edgea, ae_mask, ae_mask_p, pop_mask)
        finally:
            self._static_mask = None

    def compute_adj_weights(self, nodes, edges, pop_mask, adj_scale=4.0):
        """
        Override: use the Hard-Concrete router instead of cosine + sigmoid.

        Args:
            nodes: [B, N_V, d_a] — vertex adjacency features
            edges: [B, N_E, d_a] — edge adjacency features
            pop_mask: population mask (used for baseline pop_loss computation)
            adj_scale: unused (kept for API compat)

        Returns:
            adj_n:    [B, N_V, N_E] — raw logits (not used downstream, but kept for API)
            adjsig:   [B, N_V, N_E] — STE adjacency (used by MHEAgg, MHEDist)
            adjthr:   [B, N_V, N_E] — hard binary adjacency (used by MHHESA)
            pop_loss: scalar — population + balance loss combined
        """
        assert self._router is not None, "Router not set! Call set_router() first."

        # The router takes vertex/edge adjacency features and returns
        # hard binary adjacency (via STE) and soft probabilities
        assert self._static_mask is not None, "Static hierarchy mask was not supplied."
        A_ste, A_soft, bal_loss = self._router(nodes, edges, static_mask=self._static_mask)
        # A_ste: [B, N_V, N_E] — STE binary adjacency
        # A_soft: [B, N_V, N_E] — soft probabilities
        # bal_loss: scalar — load balance loss

        # Store bal_loss for retrieval by the Lightning module
        self._last_bal_loss = bal_loss

        # For downstream attention layers:
        # adjsig = soft adjacency weights → used by MHEAgg, MHEDist (Hadamard masking)
        # adjthr = hard binary mask → used by MHHESA (self-attention grouping)
        adjsig = A_ste
        adjthr = A_ste

        # Compute population loss from hard binary counts
        # This matches the baseline's logic: count members per edge, penalize
        # if too many or too few
        if (self.pop_level is not None) and self.training:
            # A_ste is approximately binary (0 or 1 via STE)
            # column_sums: [B, N_E] — number of vertices per edge
            column_sums = A_ste.detach().sum(dim=-2)  # [B, N_E]

            # positive penalty: too many members
            pop_loss = (F.relu(column_sums - self.pop_level[0]) ** 1.0).sum(dim=-1)
            # negative penalty: too few members
            pop_loss += (F.relu(self.pop_level[1] - column_sums) ** 1.0).sum(dim=-1)
        else:
            pop_loss = 0

        # Combine pop_loss with bal_loss for return through the standard interface
        # The Lightning module will weight them separately via lambda_bal
        combined_loss = pop_loss
        if not isinstance(bal_loss, (float, int)):
            weighted_bal_loss = self._bal_loss_weight * bal_loss
            combined_loss = weighted_bal_loss if isinstance(combined_loss, (float, int)) else combined_loss + weighted_bal_loss

        # adj_n is unused downstream but kept for API compatibility
        adj_n = adjsig

        return adj_n, adjsig, adjthr, combined_loss


class HgVTNetGate3(HypergraphNet):
    """
    HgVT network with Hard-Concrete router replacing cosine adjacency.

    Creates a shared HardConcreteRouter and injects it into all blocks.
    All other architecture (attention, FFN, pooling) is identical to baseline.
    """

    def __init__(self, router_k=4, **kwargs):
        super().__init__(**kwargs)

        d_a = kwargs.get('adj_dim', 64)
        N_V = self.grid_size * self.grid_size + kwargs.get('hnode_capacity', 12)  # 112
        N_E = kwargs.get('edge_capacity', 32) + kwargs.get('hedge_capacity', 6)  # 38

        # Create the shared router
        self.router = HardConcreteRouter(
            d_a=d_a,
            num_vertices=N_V,
            num_edges=N_E,
            k_per_vertex=router_k,
        )

        # Replace baseline blocks with Gate3 blocks
        self._replace_blocks_with_gate3(**kwargs)

    def _replace_blocks_with_gate3(self, **kwargs):
        """Replace HyperGraphBlock instances with HyperGraphBlockGate3."""
        dim = kwargs.get('hidden_dim', 128)
        num_heads = kwargs.get('num_heads', 4)
        adj_dim = kwargs.get('adj_dim', 64)
        split_mode = kwargs.get('split_mode', True)
        joint_mlp = kwargs.get('joint_mlp', False)
        bind_qkv = kwargs.get('bind_qkv', False)
        use_xformers = kwargs.get('use_xformers', False)
        correct_mod = kwargs.get('correct_mod', False)
        use_nodesa = kwargs.get('use_nodesa', True)
        shared_adjproj = kwargs.get('shared_adjproj', True)
        skip_last = kwargs.get('skip_last', True)
        pop_level = kwargs.get('pop_level', None)
        drop_path = kwargs.get('drop_path', 0.1)
        drop_decay = kwargs.get('drop_decay', True)
        num_layers = kwargs.get('num_layers', 12)

        new_blocks = nn.ModuleList()
        for i in range(num_layers):
            is_last = (i == num_layers - 1)
            block_skip_last = skip_last and is_last

            if drop_decay:
                dp = drop_path * (i / max(num_layers - 1, 1))
            else:
                dp = drop_path

            block = HyperGraphBlockGate3(
                dim=dim,
                num_heads=num_heads,
                adj_dim=adj_dim,
                bind_qkv=bind_qkv,
                split_mode=split_mode,
                joint_mlp=joint_mlp,
                drop_path=dp,
                pop_level=pop_level,
                skip_last=block_skip_last,
                use_xformers=use_xformers,
                correct_mod=correct_mod,
                use_nodesa=use_nodesa,
                shared_adjproj=shared_adjproj,
                drop_adjff=(self.img_last or self.skipa_last) and is_last,
            )
            block.set_router(self.router)
            new_blocks.append(block)

        self.blocks = new_blocks

    def forward(self, x, inf_topk=None):
        """
        Forward pass — identical to baseline except blocks use router adjacency.

        The router's static_mask (ae_mask) is applied inside compute_adj_weights
        via the block override. The parent's ae_mask is still applied in the
        block's forward() via the standard `adjthr = adjthr * (1 - ae_mask)` line.
        """
        # Delegate to parent — the overridden compute_adj_weights in each
        # HyperGraphBlockGate3 handles the router call automatically
        return super().forward(x, inf_topk=inf_topk)
