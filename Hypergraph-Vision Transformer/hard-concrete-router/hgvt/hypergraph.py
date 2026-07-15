import time
import math
import itertools
from tqdm import tqdm
from packaging import version
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
import torch.distributed as dist

import pytorch_lightning as pl
from pytorch_lightning.utilities.rank_zero import rank_zero_only

import scipy.stats
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from timm.data import Mixup, FastCollateMixup, AugMixDataset
from timm.utils import AverageMeter, accuracy
from timm.optim import create_optimizer as create_timm_optimizer
from timm.scheduler import create_scheduler as create_timm_scheduler

from hgvt.ema import LitEma
from hgvt.util import instantiate_from_config

# cosinelr implements 
#     _get_lr(t) -> list, this returns a list for the current stage
#     get_cycle_length(cycles) -> int
# Scheduler implements
#     state_dict() -> dict
#     load_state_dict(dict)
#     _get_values(t, on_epoch) -> list: [calls: _get_lr]
#    step(epoch): [calls, _get_values, _add_noise, update_groups]
#    step_update(num_updates): [calls, _get_values, _add_noise, update_groups]
#    update_groups(values):
#    _add_noise(lrs, t) [calls _is_apply_noise, _calculate_noise]
#    _is_apply_noise(t)
#    _calculate_noise(t)

class TimmStepLRScheduler(torch.optim.lr_scheduler.LRScheduler):
    def __init__(self, optimizer, config):
        scheduler, num_epochs = create_timm_scheduler(optimizer=optimizer, args=config)
        self.timmscheduler = scheduler
        super().__init__(optimizer, self)
        self._last_lr = 0
        self._last_epoch = 0

    def state_dict(self):
        return self.timmscheduler.state_dict()

    def load_state_dict(self, state_dict):
        self.timmscheduler.load_state_dict(state_dict)
        
    def _initial_step(self):
        self.optimizer._step_count = 0
        self._step_count = 0
        self.on_epoch(0, 0)
        self.step()

    def get_last_lr(self):
        return self.timmscheduler._get_lr(self._last_epoch) 
        
    def get_lr(self):
        return self.timmscheduler._get_lr(self._last_epoch) 

    def on_epoch(self, epoch, global_step):
        self._last_epoch = epoch
        self._global_step = global_step
        self.timmscheduler.step(epoch)
    
    def step(self):
        self._global_step += 1
        self.timmscheduler.step_update(self._global_step)
        

class HyperGraph(pl.LightningModule):
    def __init__(self,
                 model_config,
                 scheduler_config=None,
                 ckpt_path=None,
                 ignore_keys=[],
                 monitor=None,
                 mon_mode=None,
                 save_top_k=3,
                 use_ema=False,
                 ema_decay=0.9999,
                 log_finegrained=False,
                 compile_model=False,
                 log_experts=False,
                 # === Criteron args ===
                 label_smoothing=0.1,   # cross-entropy label smoothing
                 mixup_active=True,     # set mixup active so we can change the loss type
                 # === loss weights ===
                 diversity_weight=1.0, 
                 pop_weight=1.0,
                 exp_weight=1.0,
                 # === optimizer parameters ===
                 timm_optimizer=None, # overrides torch optimizer
                 #learning_rate, # this is part of PTL
                 opt_beta1=0.9,
                 opt_beta2=0.999,
                 opt_weight_decay=0.01,
                 opt_eps=1.0e-6,
                 ):
        super().__init__()
        # save important flags
        self.use_ema = use_ema
        self.log_finegrained = log_finegrained

        self.timm_optimizer = timm_optimizer

        # initialize the model
        model = instantiate_from_config(model_config)

        # compile if enabled
        if compile_model and (version.parse(torch.__version__) >= version.parse("2.0.0")):
            # notes:
            #  - dynamic=False is require to prevent failures with symbolic tensor sizes
            #  - cudagraphs seem to have a bug with this version of pytorch, where scatter operations result in NaNs
            #  - epilogue_fusion and max_autotune provide a small speedup, but reduce GPU utilization which is not worth it
            #  - shape padding seems to be important to prevent misaligned memory accesses
            compile_opts = {
                'dynamic' : False,          # disables dynamic tensors
                #'fullgraph' : True,        # throws an error if there is a dynamic flow break
                #'mode': "reduce-overhead", # should reduce python overhead - useful for small batches
                #'mode': "max-autotune",    # uses triton matmuls and convs for CUDA
                'options' : {
                    #'triton.cudagraphs' : True, # should reduce python overhead
                    #'epilogue_fusion'    : True, #fuses pointwise ops into templates. Requires max_autotune to also be set
                    #'max_autotune'       : True, #which will profile to pick the best matmul configuration
                    'shape_padding'     : True, # pads tensors to better align to GPU acceses    
                },
            }
            #torch._dynamo.config.suppress_errors = True
            torch.use_deterministic_algorithms(True) # this might fix the NaN with cudagraphs
            print("--- Compiling Hypergraph ---")
            print(" opts=", compile_opts)
            self.model = torch.compile(model, **compile_opts)
        else:
            self.model = model

        # check for mixup enabled
        self.mixup_active = mixup_active
       
        if self.mixup_active:
            # smoothing is handled with mixup target transform
            self.train_loss_fn = SoftTargetCrossEntropy()
            # set the mixup function - this was moved to the dataloader
            #mixup_args = dict(
            #    mixup_alpha=0.8, 
            #    cutmix_alpha=1.0, 
            #    cutmix_minmax=None,
            #    prob=1.0, 
            #    switch_prob=0.5, 
            #    mode='batch',
            #    label_smoothing=0.1, 
            #    num_classes=1000
            #)
            #self.mixup_fn = Mixup(**mixup_args)
        elif label_smoothing:
            # use cross entropy with label smoothing
            self.train_loss_fn = LabelSmoothingCrossEntropy(smoothing=label_smoothing)
        else:
            # otherwise use normal cross-entropy
            self.train_loss_fn = torch.nn.CrossEntropyLoss()

        # val/test is always vanilla CE loss
        self.val_loss_fn = torch.nn.CrossEntropyLoss()
        self.log_experts = log_experts
        
        # loss weights
        self.diversity_weight = diversity_weight
        self.pop_weight = pop_weight
        self.exp_weight = exp_weight

        # copy optimizer parameters
        self.opt_beta1 = opt_beta1
        self.opt_beta2 = opt_beta2
        self.opt_weight_decay = opt_weight_decay
        self.opt_eps = opt_eps

        # book keeping flag
        self.bad_state = False
        self.fg_step = 0

        self.use_scheduler = scheduler_config is not None
        if self.use_scheduler:
            self.scheduler_config = scheduler_config
       
        # setup monitoring
        self.save_top_k = save_top_k
        if mon_mode is not None:
            self.mon_mode = mon_mode
        if monitor is not None:
            self.monitor = monitor

        # setup EMA
        if self.use_ema:
            self.model_ema = LitEma(self.model, decay=ema_decay)
            # buffer count
            count = len(list(self.model_ema.buffers()))
            # print the feedback
            print(f"Keeping EMAs of {count}.")

        # initialize from checkpoint if set
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)

    def init_from_ckpt(self, path, ignore_keys=list()):
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del sd[k]
        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")

    @contextmanager
    def ema_scope(self, context=None, verbose=True):
        if self.use_ema:
            self.model_ema.store(self.model.parameters(), verbose=verbose)
            self.model_ema.copy_to(self.model)
            if (context is not None) and verbose:
                print(f"{context}: Switched to EMA weights")
        try:
            yield None
        finally:
            if self.use_ema:
                self.model_ema.restore(self.model.parameters(), verbose=verbose)
                if (context is not None) and verbose:
                    print(f"{context}: Restored training weights")
    
    def forward(self, x, predictions_only=False, inf_topk=None):
        # run the model
        outputs = self.model(x, inf_topk=inf_topk)
        
        # extract the outputs
        if predictions_only:
            return outputs[0] # only return the class predictions (first element)
        else:
            return outputs    # return everything, including loss

    @torch.no_grad()
    def get_input(self, batch, no_aug=False):
        # load the data tuple, we already colated it into a pair
        images, labels = batch

        # fix the image dims if we have to
        if len(images.shape) == 3: #(B,H,W) -> (B,H,W,C)
            images = images[..., None]

        # only rearrange if channels are in the last dim
        if (images.shape[-1] == 3) or (images.shape[-1] == 1): 
            images = rearrange(images, 'b h w c -> b c h w')

        # make sure the images are in contiguous memory
        images = images.to(memory_format=torch.contiguous_format)

        # convert to float32 if training in this precision
        if self.trainer.precision == 32:
             images = images.float()
                
        return images, labels


    def training_step(self, batch):
        # get the inputs first
        images, labels = self.get_input(batch)

        # run the model on the images x 
        out, dloss, pop, eloss = self(images)

        # extract the loss
        div_loss = dloss.mean() if not isinstance(dloss,float) else 0.0
        pop_loss = pop.mean() if not isinstance(pop,float) else 0.0
        exp_loss = eloss.mean() if not isinstance(eloss,float) else 0.0

        # compute the criterion loss and sum the terms
        ce_loss = self.train_loss_fn(out, labels)
        loss = ce_loss
        loss += self.diversity_weight*div_loss 
        loss += self.pop_weight*pop_loss 
        loss += self.exp_weight*exp_loss

        loss_dict = {
            "train/total_loss": loss.clone().detach(),
            "train/ce_loss":  ce_loss.detach(),
            "train/div_loss": div_loss.detach() if not isinstance(div_loss,float) else 0.0,
            "train/pop_loss": pop_loss.detach() if not isinstance(pop_loss,float) else 0.0,
            "train/exp_loss": exp_loss.detach() if not isinstance(exp_loss,float) else 0.0,
        }

        # do logging
        self.log_dict(loss_dict, prog_bar=False,
                      logger=True, on_step=True, on_epoch=True)

        # log the losses
        self.log("ce", loss_dict["train/ce_loss"], prog_bar=True, logger=False, on_step=True, on_epoch=False)
        self.log("div", loss_dict["train/div_loss"], prog_bar=True, logger=False, on_step=True, on_epoch=False)
        self.log("pop", loss_dict["train/pop_loss"], prog_bar=True, logger=False, on_step=True, on_epoch=False)
        self.log("exp", loss_dict["train/exp_loss"], prog_bar=True, logger=False, on_step=True, on_epoch=False)

        # log the global step
        self.log("global_step", self.global_step,
                 prog_bar=True, logger=True, on_step=True, on_epoch=False)

        # if using a scheduler, log the absolute lr
        if self.use_scheduler:
            lr = self.optimizers().param_groups[-1]['lr']
            self.log('lr_abs', lr, prog_bar=True, logger=True, on_step=True, on_epoch=False)

        return loss

    
    def _on_train_batch_end(self, *args, **kwargs):
        # don't need to do any updating if not using EMA
        if not self.use_ema:
            return

        # if using EMA, should prevent corrupting the EMA model so that restarting is possible
        
        # Check for NaNs/Infs in gradients
        bad_state_detected = False
        for name, param in self.named_parameters():
            if (torch.isnan(param.data).any() or torch.isinf(param.data).any() or 
                param.grad is not None and (torch.isnan(param.grad).any() or torch.isinf(param.grad).any())):
                print(f'Detected NaN or Inf in {name}, recovering from last checkpoint')

                # found a bad state, can stop checking now
                bad_state_detected = True
                break

        # if the state is okay, then update the ema model
        if not bad_state_detected:
            self.model_ema(self.model)
        else: # reset broken optimizer states
            # let's just error out for now
            self.bad_state = True
            assert False

    def on_train_batch_end(self, *args, **kwargs):
        # update the EMA model 
        # Note: split because this function returns early if ema is disabled
        self._on_train_batch_end(args, kwargs)

        # prevent logging if not training, and don't log for each gradient accumulation it, only on a new step
        if self.log_finegrained and self.training and (self.global_step != self.fg_step):
            self.fg_step = self.global_step
            self.log_dict(self._log_finegrained(), prog_bar=False, logger=True, on_step=True, on_epoch=False)

    def on_train_epoch_end(self):
        # Get the scheduler assigned by Lightning
        schedulers = self.lr_schedulers()
        if not isinstance(schedulers, list):
            schedulers = [schedulers]

        for scheduler in schedulers:
            # Check if the scheduler has an on_epoch method and call it
            if hasattr(scheduler, 'on_epoch'):
                scheduler.on_epoch(self.trainer.current_epoch + 1, self.global_step)
    
    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        # get the inputs first
        images, labels = self.get_input(batch, no_aug=True)
        
        # run the model on the images x, but only return the class predictions
        output = self(images, predictions_only=True)
        
        # compute the ce_loss and accuracy
        ce_loss = self.val_loss_fn(output, labels)

        acc1, acc5 = accuracy(output, labels, topk=(1, 5))
        
        # update the meters
        self.losses_m.update(ce_loss.item(), images.size(0))
        self.top1_m.update(acc1.item(), output.size(0))
        self.top5_m.update(acc5.item(), output.size(0))

        if self.log_experts:
            # get the metrics
            top1_kindices = self.model._khot.view(-1)
            top1_kscores = self.model._kscores
            num_experts = top1_kscores.shape[-1]
            
            # ----- compute the balanced metric ----
            # entropy should be close to log2(num_experts) for well ballanced 
            # if the entropy is lower, it means predictions are too concentrated
            histogram = torch.bincount(top1_kindices, minlength=num_experts)
            histogram = histogram.float() / torch.sum(histogram)
            balance_entropy = scipy.stats.entropy(histogram.cpu().numpy(), base=2)
            self.k_diversity_m.update(balance_entropy / math.log2(num_experts), output.size(0))

            # ---- compute the confidence entropy ----
            top1_probs = torch.gather(top1_kscores, 1, top1_kindices.unsqueeze(-1)).squeeze(1)
            #log_probs = torch.log(top1_kscores + 1e-9)
            #entropy_per_sample = -torch.sum(top1_kscores * log_probs, dim=1)
            top1_cross_entropy = -torch.log(top1_probs + 1e-9)
            self.k_entropy_m.update(top1_cross_entropy.mean().item(), output.size(0))
            # invert entropy for confidence (higher entropy means lower confidence)
            #confidence_from_entropy = 1.0 - entropy_per_sample / math.log(num_experts)
            #self.k_entropy_m.update(confidence_from_entropy.mean().item(), output.size(0))
            
        else:
            self.k_entropy_m.update(0, output.size(0))
            self.k_diversity_m.update(0, output.size(0))

    @torch.no_grad()
    def test_step(self, batch, batch_idx):
        end_time = time.time()

        # apply a validation step
        self.validation_step(batch, batch_idx)

        self.batch_time_m.update(time.time() - end_time)
    
    def start_validation(self):
        if self.log_experts:
            self.model._SAVEKHOT = True
            
        # initialize the loss and top1/5 meter
        self.losses_m = AverageMeter()
        self.top1_m = AverageMeter()
        self.top5_m = AverageMeter()
        # also add expert stats
        self.k_entropy_m = AverageMeter()
        self.k_diversity_m = AverageMeter()

    def on_validation_epoch_start(self):
        # just start the validation
        self.start_validation()
    
    def on_test_epoch_start(self):
        self.testing = True
        if self.trainer.global_rank == 0:
            print("")
            print("Starting test ....")

        # initialize the batch time meter
        self.batch_time_m = AverageMeter()

        # apply normal validation start
        self.start_validation()


    def stop_validation(self, reduce_time=False):

        # get the world size
        world_size = dist.get_world_size()
        
        # Concatenate features from all batches
        losses_m = torch.tensor([self.losses_m.avg], device=self.device)
        top1_m = torch.tensor([self.top1_m.avg], device=self.device)
        top5_m = torch.tensor([self.top5_m.avg], device=self.device)
        kentropy_m = torch.tensor([self.k_entropy_m.avg], device=self.device)
        kdiversity_m = torch.tensor([self.k_diversity_m.avg], device=self.device)
            
        # allocate the gather features from all GPUs
        gathered_losses_m = [torch.zeros_like(losses_m) for _ in range(world_size)]
        gathered_top1_m = [torch.zeros_like(top1_m) for _ in range(world_size)]
        gathered_top5_m = [torch.zeros_like(top5_m) for _ in range(world_size)]
        gathered_kentropy_m = [torch.zeros_like(kentropy_m) for _ in range(world_size)]
        gathered_kdiversity_m = [torch.zeros_like(kdiversity_m) for _ in range(world_size)]
        
        # perform the gather
        dist.all_gather(gathered_losses_m, losses_m)
        dist.all_gather(gathered_top1_m, top1_m)
        dist.all_gather(gathered_top5_m, top5_m)
        dist.all_gather(gathered_kentropy_m, kentropy_m)
        dist.all_gather(gathered_kdiversity_m, kdiversity_m)
        
        # Concatenate features from all GPUs and mean
        final_losses_m = torch.cat(gathered_losses_m, dim=0).mean()
        final_top1_m = torch.cat(gathered_top1_m, dim=0).mean()
        final_top5_m = torch.cat(gathered_top5_m, dim=0).mean()
        final_kentropy_m = torch.cat(gathered_kentropy_m, dim=0).mean()
        final_kdiversity_m = torch.cat(gathered_kdiversity_m, dim=0).mean()

        if reduce_time:
            batch_time_m = torch.tensor([self.batch_time_m.avg], device=self.device)
            gathered_batch_time_m = [torch.zeros_like(batch_time_m) for _ in range(world_size)]
            dist.all_gather(gathered_batch_time_m, batch_time_m)
            final_batch_time_m = torch.cat(gathered_batch_time_m, dim=0).mean()
        else:
            final_batch_time_m = None

        return final_losses_m, final_top1_m, final_top5_m, final_kentropy_m, final_kdiversity_m, final_batch_time_m
        
    
    def on_validation_epoch_end(self, *args, **kwargs):

        if self.log_experts:
            self.model._SAVEKHOT = False
        
        # gather the results
        final_losses_m, final_top1_m, final_top5_m, final_kentropy_m, \
            final_kdiversity_m, _ = self.stop_validation(reduce_time=False)

        # Log the results
        self.log('val/ce_loss', final_losses_m,  prog_bar=False, logger=True, on_step=False, on_epoch=True)     
        self.log('val/top1', final_top1_m,  prog_bar=False, logger=True, on_step=False, on_epoch=True)  
        self.log('val/top5', final_top5_m,  prog_bar=False, logger=True, on_step=False, on_epoch=True) 
        if self.log_experts:
            self.log('val/kentropy', final_kentropy_m,  prog_bar=False, logger=True, on_step=False, on_epoch=True) 
            self.log('val/kdiversity', final_kdiversity_m,  prog_bar=False, logger=True, on_step=False, on_epoch=True) 
    
    def test_epoch_end(self, *args, **kwargs):
        if self.log_experts:
            self.model._SAVEKHOT = False
            
        if self.trainer.global_rank == 0:
            print("")
            print("Test Complete. Gathering ....")

        # gather the results
        final_losses_m, final_top1_m, final_top5_m, final_kentropy_m, \
            final_kdiversity_m, final_batch_time_m = self.stop_validation(reduce_time=True)
        
        # Log the results
        self.log('test/ce_loss', final_losses_m,  prog_bar=True, logger=True, on_step=False, on_epoch=True)     
        self.log('test/top1', final_top1_m,  prog_bar=True, logger=True, on_step=False, on_epoch=True)  
        self.log('test/top5', final_top5_m,  prog_bar=True, logger=True, on_step=False, on_epoch=True) 
        self.log('test/batch_time', final_batch_time_m,  prog_bar=True, logger=True, on_step=False, on_epoch=True)
        if self.log_experts:
            self.log('test/kentropy', final_kentropy_m,  prog_bar=False, logger=True, on_step=False, on_epoch=True) 
            self.log('test/kdiversity', final_kdiversity_m,  prog_bar=False, logger=True, on_step=False, on_epoch=True) 
    
    def configure_optimizers(self):

        if self.timm_optimizer is not None:
            # create the timm optimizer instead
            opt = create_timm_optimizer(self.timm_optimizer, model=self.model)
            # also create the timm scheduler
            if self.use_scheduler:
                assert 'target' not in self.scheduler_config, "cannot create a timm scheduler from targer"
                #scheduler, num_epochs = create_timm_scheduler(, optimizer=opt)
                print("Setting up LambdaLR scheduler...")
                timm_scheduler = TimmStepLRScheduler(optimizer=opt, config=self.scheduler_config)
                # update the scheduler with the current epoch
                timm_scheduler.on_epoch(self.trainer.current_epoch, self.global_step)
                scheduler = [
                    {
                        'scheduler': timm_scheduler,
                        'interval': 'step',
                        'frequency': 1
                    }]
                return [opt], scheduler
        else: # create a pytorch optimizer
            # create the optimizer - using AdamW
            opt = torch.optim.AdamW(self.model.parameters(),
                                       lr=self.learning_rate, 
                                       betas=(self.opt_beta1, self.opt_beta2), 
                                       weight_decay=self.opt_weight_decay, 
                                       eps=self.opt_eps
                                   )
    
            # create the LR scheduler
            if self.use_scheduler:
                assert 'target' in self.scheduler_config, "Scheduler config requires a target"
                scheduler = instantiate_from_config(self.scheduler_config)
    
                print("Setting up LambdaLR scheduler...")
                scheduler = [
                    {
                        'scheduler': LambdaLR(opt, lr_lambda=scheduler.schedule),
                        'interval': 'step',
                        'frequency': 1
                    }]
                return [opt], scheduler
        return opt
        
    @torch.no_grad()
    def _log_finegrained(self):

        log_dict = {}

        # try-catch so that it works without the optimizers
        try:
            opt = self.optimizers()
            if isinstance(opt, list):
                opt = opt[0]
    
            # get the optimizer mult factor if it exists
            if hasattr(opt, "_multiply_factor"):
                mult_fact = opt._multiply_factor
            else:
                mult_fact = 1.0
        except:
            mult_fact = 1.0

        # define the global grad params to aggregated
        total_grads = 0
        gmax_grad = 0
        gnorm_grad = 0
        
        # based on code from metaseq' trainer
        # https://github.com/facebookresearch/metaseq 
        # perform a bunch of arch-specific gradient metrics
        for name, param in self.model.named_parameters():
            # if it's not training, then ignore it
            if param.grad is None:
                continue

            # can remove parts of the name if needed
            nice_name = name
            
            # threshold for near zeros
            threshold = torch.finfo(param.grad.dtype).tiny * 2
            with torch.no_grad():
                g = mult_fact*param.grad
                norm = g.norm(p=2, dim=-1, dtype=torch.float32).mean()
                max_ = g.max()
                nz = ((g > -threshold) & (g < threshold)).sum() / g.numel()
            # priorities for printing order
            log_dict[f"inspect/gnorm_{nice_name}"] = norm.item()
            log_dict[f"inspect/gmax_{nice_name}"] = max_.item()
            log_dict[f"inspect/gzero_{nice_name}"] = nz.item()

            # add the values to the aggregate
            total_grads += 1
            gmax_grad = max(gmax_grad, max_.item())
            gnorm_grad += norm.item()
            
            with torch.no_grad():
                norm = param.norm(p=2, dim=-1, dtype=torch.float32).mean()
                max_ = param.max()
                nz = ((param > -threshold) & (param < threshold)).sum() / param.numel()
            # priorities for printing order
            log_dict[f"inspect/pnorm_{nice_name}"] = norm.item()
            log_dict[f"inspect/pmax_{nice_name}"] = max_.item()
            log_dict[f"inspect/pzero_{nice_name}"] = nz.item()

        # finally add the aggregates
        log_dict[f"train/gmax"] = gmax_grad
        log_dict[f"train/gnorm"] = gnorm_grad/total_grads
        
        return log_dict

