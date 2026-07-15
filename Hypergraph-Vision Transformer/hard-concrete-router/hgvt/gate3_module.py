"""
Gate3Module — Lightning module for Gate 3 (Hard-Concrete Router).

Extends HyperGraphImproved with:
  1. Router temperature scheduling (1.0 → 0.1 from epoch 61-120)
  2. Separate balance loss tracking and weighting
  3. pop_weight and lambda_bal loss weights

All other training logic (optimizer, scheduler, validation) inherited from base.
"""

import torch
from hgvt.hypergraph_improved import HyperGraphImproved


class Gate3Module(HyperGraphImproved):
    """
    Lightning module for Gate 3 (Hard-Concrete Router).

    Extra args beyond HyperGraph:
        router_k:           int — top-k per vertex (default: 4, bug-fixed)
        lambda_bal:         float — weight for router balance loss
        temp_warmup_end:    int — epoch to start temperature annealing
        temp_anneal_end:    int — epoch to finish annealing
        temp_start:         float — initial temperature
        temp_final:         float — final temperature
    """

    def __init__(self, *args,
                 router_k=4,
                 lambda_bal=0.1,
                 temp_warmup_end=60,
                 temp_anneal_end=120,
                 temp_start=1.0,
                 temp_final=0.1,
                 **kwargs):
        super().__init__(*args, **kwargs)

        self.lambda_bal = lambda_bal
        self.temp_warmup_end = temp_warmup_end
        self.temp_anneal_end = temp_anneal_end
        self.temp_start = temp_start
        self.temp_final = temp_final

        # The base training step applies pop_weight to the block loss.  Scale
        # the embedded balance term so its effective coefficient is
        # lambda_bal without changing the tested base loss path.
        balance_scale = self.lambda_bal / self.pop_weight if self.pop_weight else 0.0
        model = self.model._orig_mod if hasattr(self.model, '_orig_mod') else self.model
        for block in model.blocks:
            if hasattr(block, '_bal_loss_weight'):
                block._bal_loss_weight = balance_scale

    def on_train_epoch_start(self):
        """Update router temperature at the start of each epoch."""
        epoch = self.trainer.current_epoch
        temp = self._get_temperature(epoch)

        # Set the temperature buffer on the router
        # Check _orig_mod first for torch.compiled models
        if hasattr(self.model, '_orig_mod') and hasattr(self.model._orig_mod, 'router'):
            self.model._orig_mod.router.temperature.fill_(temp)
        elif hasattr(self.model, 'router'):
            self.model.router.temperature.fill_(temp)

        self.log('router_temp', temp, prog_bar=False, logger=True,
                 on_step=False, on_epoch=True)

    def on_train_epoch_end(self):
        """Call parent's epoch end (for scheduler updates)."""
        super().on_train_epoch_end()

    def _get_temperature(self, epoch):
        """
        Router temperature schedule:
          epochs 0..warmup_end       → temp_start (1.0)
          epochs warmup_end..anneal_end → linear anneal to temp_final (0.1)
          epochs anneal_end+         → temp_final (0.1)
        """
        if epoch <= self.temp_warmup_end:
            return self.temp_start
        elif epoch <= self.temp_anneal_end:
            t = (epoch - self.temp_warmup_end) / (self.temp_anneal_end - self.temp_warmup_end)
            return self.temp_start + (self.temp_final - self.temp_start) * t
        else:
            return self.temp_final

    def training_step(self, batch):
        """
        Training step with separate balance loss logging.

        The balance loss is already combined into pop_loss by the block's
        compute_adj_weights override. We log it separately here for monitoring.
        """
        # Use the parent's training_step which handles CE + div + pop + exp
        loss = super().training_step(batch)

        # Log balance loss from the router blocks for monitoring
        if self.training and hasattr(self.model, 'router'):
            # Aggregate bal_loss from all blocks
            total_bal = 0.0
            count = 0
            model = self.model._orig_mod if hasattr(self.model, '_orig_mod') else self.model
            for block in model.blocks:
                if hasattr(block, '_last_bal_loss') and not isinstance(block._last_bal_loss, (float, int)):
                    total_bal = total_bal + block._last_bal_loss.detach()
                    count += 1
                elif hasattr(block, '_last_bal_loss') and isinstance(block._last_bal_loss, (float, int)):
                    total_bal += block._last_bal_loss
                    count += 1

            if count > 0:
                avg_bal = total_bal / count if isinstance(total_bal, (float, int)) else total_bal / count
                self.log('train/bal_loss', avg_bal, prog_bar=True, logger=True,
                         on_step=True, on_epoch=False)

        return loss
