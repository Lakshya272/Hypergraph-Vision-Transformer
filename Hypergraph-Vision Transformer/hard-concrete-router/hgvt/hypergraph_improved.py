"""
HyperGraphImproved — Lightning module subclass of the author's HyperGraph.
Adds a single-GPU validation fix on top of the original training loop.
All other functionality (optimizer, scheduler, training_step, etc.) is inherited as-is.
"""

from hgvt.hypergraph import HyperGraph


class HyperGraphImproved(HyperGraph):
    """
    Improved Lightning module with single-GPU validation fix.

    The base HyperGraph.on_validation_epoch_end() always calls
    dist.all_gather which crashes on a single GPU. This override
    detects single-GPU mode and reads from local meters directly.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def on_validation_epoch_end(self, *args, **kwargs):
        """
        Override to handle single-GPU validation without dist.all_gather.
        The original code always calls dist.all_gather which fails on single GPU.
        """
        if self.log_experts:
            self.model._SAVEKHOT = False

        # Check if we're in a distributed setting
        try:
            import torch.distributed as dist
            is_distributed = dist.is_initialized() and dist.get_world_size() > 1
        except:
            is_distributed = False

        if is_distributed:
            # Use the original gather-based approach
            final_losses_m, final_top1_m, final_top5_m, final_kentropy_m, \
                final_kdiversity_m, _ = self.stop_validation(reduce_time=False)
        else:
            # Single GPU — just use the local meters directly
            final_losses_m = self.losses_m.avg
            final_top1_m = self.top1_m.avg
            final_top5_m = self.top5_m.avg
            final_kentropy_m = self.k_entropy_m.avg
            final_kdiversity_m = self.k_diversity_m.avg

        # Log the results
        self.log('val/ce_loss', final_losses_m, prog_bar=False, logger=True, on_step=False, on_epoch=True)
        self.log('val/top1', final_top1_m, prog_bar=True, logger=True, on_step=False, on_epoch=True)
        self.log('val/top5', final_top5_m, prog_bar=False, logger=True, on_step=False, on_epoch=True)
        if self.log_experts:
            self.log('val/kentropy', final_kentropy_m, prog_bar=False, logger=True, on_step=False, on_epoch=True)
            self.log('val/kdiversity', final_kdiversity_m, prog_bar=False, logger=True, on_step=False, on_epoch=True)
