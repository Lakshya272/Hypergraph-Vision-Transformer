"""
Hard-Concrete Subset Router — Gate 3 Only

Replaces the fixed A = σ(4 · cosine) adjacency formula entirely.

This is a Hard-Concrete / subset relaxation approach (Xie & Ermon,
"Reparameterizable Subset Sampling"). NOT Gumbel-Top-k (Kool et al.).

Design:
  - Q/K projections from vertex/edge adjacency features
  - Gumbel noise + straight-through estimator during training
  - Top-K selection per vertex (k=4 for HgVT-Lt — BUG FIX from reference k=8)
  - Temperature buffer controlled externally by Lightning module
  - Load balance loss to encourage uniform edge utilization

BUG FIX: k_per_vertex=4 (not 8 as in the reference). With N_E=38 edges and
k=8, the average column sum is 23.6, which makes the population loss target
of β=20.7 trivially satisfied and removes all regularization pressure.
With k=4, avg column sum ≈ 11.8, keeping pop_loss meaningful.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HardConcreteRouter(nn.Module):
    """
    Hard-Concrete subset router for learnable hypergraph adjacency.

    Produces a binary adjacency matrix Â [B, N_V, N_E] where each vertex
    connects to its top-K edges. Gradients flow through the soft STE intermediate.

    Args:
        d_a:            Adjacency feature dimension (e.g. 64)
        num_vertices:   Total vertices (112 = 100 iV + 12 vV)
        num_edges:      Total hyperedges (38 = 32 pE + 6 vE)
        k_per_vertex:   Top-k connections per vertex (default: 4 — BUG FIX)
    """

    def __init__(self, d_a, num_vertices, num_edges, k_per_vertex=4):
        super().__init__()
        self.d_a = d_a
        self.num_vertices = num_vertices
        self.num_edges = num_edges
        self.k_per_vertex = k_per_vertex
        self.scale = d_a ** -0.5

        # Q projection: from vertex adjacency features
        self.q_proj = nn.Linear(d_a, d_a, bias=False)
        # K projection: from edge adjacency features
        self.k_proj = nn.Linear(d_a, d_a, bias=False)

        # Temperature — set externally by the training loop
        self.register_buffer('temperature', torch.ones(1))

    def forward(self, X_V_adj, X_E_adj, static_mask=None):
        """
        Args:
            X_V_adj:     [B, N_V, d_a] — vertex adjacency features
            X_E_adj:     [B, N_E, d_a] — edge adjacency features
            static_mask: [1, N_V, N_E] — static hierarchy mask (1 = forbidden connection)
                         Virtual hyperedges must NEVER connect to image vertices.

        Returns:
            A_hard:      [B, N_V, N_E] — hard binary adjacency (STE)
            A_soft:      [B, N_V, N_E] — soft probabilities (for gradient flow)
            bal_loss:    scalar — load balancing loss
        """
        B = X_V_adj.shape[0]

        Q = self.q_proj(X_V_adj)  # [B, N_V, d_a]
        K = self.k_proj(X_E_adj)  # [B, N_E, d_a]

        # Compute raw logits
        logits = torch.bmm(Q, K.transpose(-1, -2)) * self.scale  # [B, N_V, N_E]

        # Apply static hierarchy mask BEFORE routing
        # static_mask: 1 = forbidden, 0 = allowed
        if static_mask is not None:
            logits = logits + static_mask.to(logits.dtype) * -1e9

        if self.training:
            # ── Training: Gumbel noise + STE ──
            U = torch.rand_like(logits).clamp(1e-8, 1 - 1e-8)
            gumbel_noise = -torch.log(-torch.log(U))
            noisy_logits = (logits + gumbel_noise) / self.temperature

            # Hard mask via top-K per vertex
            A_hard = self._topk_mask(noisy_logits, self.k_per_vertex)

            # Soft probabilities for gradient flow
            A_soft = F.softmax(noisy_logits, dim=-1)

            # Straight-through estimator: forward uses hard, backward uses soft
            A_ste = A_hard - A_soft.detach() + A_soft

            # Load balancing loss
            bal_loss = self.load_balance_loss(A_soft, A_hard)

            return A_ste, A_soft, bal_loss
        else:
            # ── Inference: deterministic, no noise ──
            A_hard = self._topk_mask(logits, self.k_per_vertex)
            return A_hard, A_hard, torch.tensor(0.0, device=logits.device)

    def _topk_mask(self, logits, k):
        """
        Select top-K edges per vertex, producing a binary mask.

        Args:
            logits: [B, N_V, N_E]
            k:      number of edges to keep per vertex

        Returns:
            mask: [B, N_V, N_E] with 1s at top-K positions
        """
        k = min(k, logits.shape[-1])
        topk_vals, _ = torch.topk(logits, k, dim=-1)
        threshold = topk_vals[:, :, -1:]

        # Compare logits against the threshold
        mask = (logits >= threshold).to(logits.dtype)
        return mask

    @staticmethod
    def load_balance_loss(router_probs, A_hard):
        """
        Load balancing loss to encourage uniform edge utilization.

        Based on Switch Transformer (Fedus et al., 2021).

        Args:
            router_probs: [B, N_V, N_E] soft softmax probabilities
            A_hard:       [B, N_V, N_E] hard binary mask

        Returns:
            loss: scalar
        """
        N_E = router_probs.shape[-1]
        f_j = A_hard.float().mean(dim=[0, 1])
        P_j = router_probs.mean(dim=[0, 1])
        return N_E * (f_j * P_j).sum()
