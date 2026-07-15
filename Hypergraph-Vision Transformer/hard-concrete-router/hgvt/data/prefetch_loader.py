""" CUDA Prefetcher

Prefetcher inspired by NVIDIA APEX example at
https://github.com/NVIDIA/apex/commit/d5e2bb4bdeedd27b1dfaf5bb2b24d6c000dee9be#diff-cf86c282ff7fba81fad27a559379d5bf

Updated based on PrefetchLoader example at
https://github.com/huggingface/pytorch-image-models/blob/main/timm/data/loader.py
and
https://github.com/HenryJia/Lighter/blob/master/lighter/train/loaders.py
"""

import os, sys
import numpy as np
from functools import partial
from threading import Thread
from queue import Queue

import torch
import torch.utils.data

from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.random_erasing import RandomErasing
from timm.data.mixup import FastCollateMixup, Mixup

from omegaconf import OmegaConf, ListConfig
import pytorch_lightning as pl
from hgvt.util import instantiate_from_config

# get the local rank
local_rank = int(os.getenv("LOCAL_RANK", 0))  # Default to 0 if not running in distributed mode

def adapt_to_chs(x, n):
    if not isinstance(x, (tuple, list)):
        x = tuple(repeat(x, n))
    elif len(x) != n:
        x_mean = np.mean(x).item()
        x = (x_mean,) * n
        print(f'Pretrained mean/std different shape than model, using avg value {x}.')
    else:
        assert len(x) == n, 'normalization stats must match image channels'
    return x


class PrefetchLoader:
    """
      Class for loading from CPU memory to device memory without blocking      
      Parameters
      ----------
      loader: Pytorch dataloader object
            The PyTorch dataset we're loading
      fp16: Boolean
            Should the images be converted into FP16?
      img_dtype: torch.dtype
            Image connversion type if not fp16
      ----------
      channels: Integer
            Number of image channels for default normalization
      mean: float, list(float)
            Normalization mean for each channel. if len(mean) != channels, will replicate ave(mean)
      std: float, list(float)
            Normalization standard deviation for each channel. if len(std) != channels, will replicate with ave(std)
      ----------
      
    """
    def __init__(
            self,
            loader,
            # === async configs ===
            fp16=False,
            bf16=False,
            img_dtype=torch.float32,
            flatten_labels=True,
            normalize=True,
            # === normalization setup ===
            channels=3,
            mean=IMAGENET_DEFAULT_MEAN,
            std=IMAGENET_DEFAULT_STD,
            # === random erase ===
            re_prob=0.,
            re_mode='const',
            re_count=1,
            re_num_splits=0,
            # === mixup args ===
            label_smoothing=0.1,   # cross-entropy label smoothing
            mixup=0.0,             # mixup alpha, mixup enabled if > 0
            cutmix=0.0,            # cutmix alpha, cutmix enabled if > 0
            cutmix_minmax=None,    # cutmix alpha, cutmix enabled if > 0
            mixup_prob=1.0,        # Probability of performing mixup or cutmix when either/both is enabled
            mixup_switch_prob=0.5, # Probability of switching to cutmix when both mixup and cutmix enabled
            mixup_mode='batch',    # How to apply mixup/cutmix params. Per "batch", "pair", or "elem"
            mixup_off_epoch=0,     # Turn off mixup after this epoch, disabled if 0
            num_classes=1000,      # number of classes for label smoothing
        ):

        mean = adapt_to_chs(mean, channels)
        std = adapt_to_chs(std, channels)
        normalization_shape = (1, channels, 1, 1)

        self.loader = loader
        #self.device = torch.device(f"cuda:{local_rank}")
        self.device = device = torch.device("cuda")
        

        # check for mixup enabled
        self.mixup_active = mixup > 0 or cutmix > 0. or cutmix_minmax is not None
        self.mixup_fn = None
        if self.mixup_active:
            # set the mixup function
            mixup_args = dict(
                mixup_alpha=mixup, 
                cutmix_alpha=cutmix, 
                cutmix_minmax=cutmix_minmax,
                prob=mixup_prob, 
                switch_prob=mixup_switch_prob, 
                mode=mixup_mode,
                label_smoothing=label_smoothing, 
                num_classes=num_classes
            )
            self.mixup_fn = Mixup(**mixup_args)
        else:
            self.mixup_fn = None

        if fp16:
            # fp16 arg is deprecated, but will override dtype arg if set for bwd compat
            img_dtype = torch.float16
        elif bf16:
            img_dtype = torch.bfloat16
            
        self.img_dtype = img_dtype
        self.normalize = normalize
        self.flatten_labels = flatten_labels
        self.mean = torch.tensor(
            [x * 255 for x in mean], device=self.device, dtype=img_dtype).view(normalization_shape)
        self.std = torch.tensor(
            [x * 255 for x in std], device=self.device, dtype=img_dtype).view(normalization_shape)
        if re_prob > 0.:
            self.random_erasing = RandomErasing(
                probability=re_prob,
                mode=re_mode,
                max_count=re_count,
                num_splits=re_num_splits,
                device=self.device,
            )
        else:
            self.random_erasing = None
        self.is_cuda = torch.cuda.is_available() and self.device.type == 'cuda'

    def post_process(self, batch, non_blocking=True):
        # split the tuple
        images, labels = batch
        # move to device in a non-blocking manner
        images = images.to(device=self.device, non_blocking=non_blocking)
        labels = labels.to(device=self.device, non_blocking=non_blocking)

        if self.normalize:
            # apply the normalization and random erase if enabled
            images = images.to(self.img_dtype).sub_(self.mean).div_(self.std)
            
        if self.random_erasing is not None:
            images = self.random_erasing(images)
    
        # make sure to flatten the labels into shape (B,) before mixup
        if self.flatten_labels:
            labels = labels.flatten()
    
        # apply mixup if enabled
        if self.mixup_fn is not None:
            images, labels = self.mixup_fn(images, labels)
            
        return images, labels

    def __iter__(self):
        first = True
        if self.is_cuda:
            stream = torch.cuda.Stream()
            stream_context = partial(torch.cuda.stream, stream=stream)
        else:
            stream = None
            stream_context = suppress

        for next_batch in self.loader:

            with stream_context():
                next_batch = self.post_process(next_batch)

            if not first:
                yield batch
            else:
                first = False

            if stream is not None:
                torch.cuda.current_stream().wait_stream(stream)

            batch = next_batch

        yield batch

    # don't include the len property since wds doesn't have it
    #def __len__(self):
    #    return len(self.loader)

    @property
    def sampler(self):
        return self.loader.sampler

    @property
    def dataset(self):
        return self.loader.dataset

class AsyncPrefetchLoader(PrefetchLoader):
    """
      Class for asynchronously loading from CPU memory to device memory
        - Extends PrefetchLoader
      
      Parameters
      ----------
      queue_size: Integer
            Size of the que used to store the data loaded to the device
    """
    def __init__(
            self,
            *args, 
            queue_size=10, 
            use_safe_loader=False,
            **kwargs
        ):
        super().__init__(*args, **kwargs)
        self.queue_size = queue_size

        # create the load stream here
        self.use_safe_loader = use_safe_loader
        self.load_stream = torch.cuda.Stream(device = self.device)
        self.queue = Queue(maxsize = self.queue_size)

        # set the first index to 0
        self.idx = 0
        self.terminate = False  # Reset termination flag

    # thus function "fixes" the issue with load_loop and early shutdown
    # however, it incurrs an additional speed penalty due to try-except
    # therefore we're better off living with the unhandled exception since
    # it does not affect the checkpoint save
    def safe_load_loop(self): # The loop that will load into the queue in the background
        try:
            for i, batch in enumerate(self.loader):
                if self.terminate:  # Check if we should terminate
                    break
                self.queue.put(self.load_instance(batch))  # Block if queue is full
        except Exception as e:
            print(f"Exception in load_loop: {e}")
        finally:
            # Put None to signal the end of the data
            self.queue.put(None)

    # this function will throw an exception when shutdown due to next(self.loader) failing
    # this is because the dataloader workers will die before the queue.put() is unblocked
    # however, this still exits without hanging, so the error is probably fine
    def load_loop(self): # The loop that will load into the queue in the background
        try:
            for i, batch in enumerate(self.loader):
                if self.terminate:  # Check if we should terminate - this will prevent spin-locking on put
                    break
                self.queue.put(self.load_instance(batch))
        except Exception as e:
            print(f"Exception in load_loop background prefetch: {e}")
        finally:
            # Signal the end by putting None into the queue
            # This is critical to prevent deadlocking the main thread
            self.queue.put(None)


    def load_instance(self, batch): # Recursive loading for each instance
        with torch.cuda.stream(self.load_stream):
            batch = self.post_process(batch, non_blocking=False)
        # sync the stream
        torch.cuda.current_stream().wait_stream(self.load_stream)

        return batch

    def __iter__(self):
        assert self.idx == 0, 'idx must be 0 at the beginning of __iter__. Are you trying to run the same instance more than once in parallel?'
        self.idx = 0
        if self.use_safe_loader:
            self.worker = Thread(target = self.safe_load_loop)
        else:
            self.worker = Thread(target = self.load_loop)
        self.worker.start()
        return self

    def __next__(self):
        # If the worker is dead and the queue is empty, we reached the end
        if not self.worker.is_alive() and self.queue.empty():
            self._join_and_reset()
            raise StopIteration

        # Try to get the next batch from the queue (blocks until available)
        batch = self.queue.get()
        self.queue.task_done() # set task done because we got the input
        
        # If the worker has put a None, it means the epoch is over
        if batch is None:
            self._join_and_reset()
            raise StopIteration

        self.idx += 1
        return batch

    def _join_and_reset(self):
        """Helper function to join the queue and worker, and reset state for the next epoch."""
        self.idx = 0
        # self.queue.join()  # Remove to prevent deadlocking/hanging when epoch ends
        if self.worker.is_alive():
            self.worker.join()

    def _cleanup_queue(self):
        """Shutdown operation: Flush the queue to unblock the worker."""
        print("Draining the queue during shutdown...")
        while not self.queue.empty():
            try:
                self.queue.get_nowait()  # Discard all remaining items
                self.queue.task_done()
            except queue.Empty:
                break
    

    # don't include the len property since wds doesn't have it
    def shutdown(self):
        """Signal the worker to stop and drain the queue to unblock."""
        print("Stopping the data loader worker...")
        self.terminate = True  # Signal the worker to terminate

        # Drain the queue to unblock any queue.put() calls
        self._cleanup_queue()

        # Wait for the worker to finish
        self._join_and_reset()
        print("Worker has stopped.")

    @property
    def sampler(self):
        return self.loader.sampler

    @property
    def dataset(self):
        return self.loader.dataset



class PrefetchLoaderFromConfig(pl.LightningDataModule):
    def __init__(self, 
                 factory_config,
                 async_config,
                 batch_size,
                 use_async=False,
                 **kwargs):
        super().__init__()

        self.async_config = async_config
        # add the batch size
        factory_config.params.batch_size = batch_size
        self.dataset_factory = instantiate_from_config(factory_config)
        self.loader_factory = AsyncPrefetchLoader if use_async else PrefetchLoader

    def train_dataloader(self):
        loader_args = self.async_config.get('train', {})
        dataset_loader = self.dataset_factory.train_dataloader()
        return self.loader_factory(dataset_loader, **loader_args)

    def val_dataloader(self):
        loader_args = self.async_config.get('val', {})
        dataset_loader = self.dataset_factory.val_dataloader()
        # Always use synchronous PrefetchLoader for validation — async queue
        # deadlocks with WebDataset's finite validation iterator
        return PrefetchLoader(dataset_loader, **loader_args)

    def test_dataloader(self):
        loader_args = self.async_config.get('test', {})
        dataset_loader = self.dataset_factory.test_dataloader()
        return PrefetchLoader(dataset_loader, **loader_args)
