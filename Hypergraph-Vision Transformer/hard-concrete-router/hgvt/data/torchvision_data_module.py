import io, os
import random
import numpy as np
import math
from functools import partial
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision

import pytorch_lightning as pl
from omegaconf import OmegaConf, ListConfig

from timm.data.transforms_factory import create_transform
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

from .torchvision_class_datasets import DATASET_REGISTRY  # Import the dataset registry


class RepeatedDataset(Dataset):
    """A dataset wrapper that repeats the underlying dataset multiple times."""
    def __init__(self, dataset, image_transform=None, label_transform=None, repeats=1):
        self.dataset = dataset
        self.image_transform = image_transform
        self.label_transform = label_transform
        self.repeats = repeats  # Number of times to repeat the dataset

    def __len__(self):
        """The length is the original length of the dataset multiplied by the repeat factor."""
        return len(self.dataset) * self.repeats

    def __getitem__(self, index):
        """Modulo the index to ensure it repeats correctly."""
        original_index = index % len(self.dataset)  # Ensure the index stays within bounds of the original dataset

        image, label = self.dataset[original_index] # Fetch the item from the original dataset
        # Apply the image transform
        if self.image_transform:
            image = self.image_transform(image)

        # Apply the label transform
        if self.label_transform:
            label = self.label_transform(label)
            
        return image, label

def tuple_collation_fn(samples, combine_tensors=True, combine_scalars=True, cat_tensors=False, batch_size=None):
    """Take a list of samples (as tuples) and create a batch, preserving the order in each tuple.
    If `combine_tensors` is True, `ndarray` or tensor objects are combined into
    tensor batches.
    :param list samples: list of samples (as tuples)
    :param bool combine_tensors: whether to turn lists of ndarrays or tensors into a single tensor/ndarray
    :param bool combine_scalars: whether to combine scalars (e.g., ints, floats) into a numpy array
    :param bool cat_tensors: whether to concatenate tensors instead of stacking them
    :param integer batch_size: clamp batchsize for repeat_aug=3. None will ignore clipping
    :returns: single sample consisting of a batch
    :rtype: list
    """
    # Initialize a list of empty lists for each position in the tuples
    num_elements = len(samples[0])
    batched = [[] for _ in range(num_elements)]

    # Populate the batched list with elements from each tuple in samples
    for sample in samples:
        for i in range(num_elements):
            batched[i].append(sample[i])

    result = []
    for i in range(num_elements):
        if isinstance(batched[i][0], (int, float)):
            if combine_scalars:
                result.append(np.array(batched[i]))
            else:
                result.append(batched[i])
        elif isinstance(batched[i][0], torch.Tensor):
            if combine_tensors:
                if cat_tensors:
                    result.append(torch.cat(batched[i], dim=0))
                else:
                    result.append(torch.stack(batched[i]))
            else:
                result.append(batched[i])
        elif isinstance(batched[i][0], np.ndarray):
            if combine_tensors:
                result.append(np.array(batched[i]))
            else:
                result.append(batched[i])
        else:
            result.append(batched[i])

    if batch_size is not None:
        # fixup the results
        for i, sample in enumerate(result):
            if isinstance(sample, (torch.Tensor, np.ndarray, list)):
                result[i] = sample[:batch_size] # take the first B elements
            else:
                pass # unknown type, skip it
    
    return result

def create_loader(
        img_size=224,
        use_prefetcher=False, # if True: Do not convert image to tensor or normalize 
        is_training=True,
        no_aug=False,
        scale=None,
        ratio=None,
        hflip=0.5,
        vflip=0.,
        color_jitter=0.4,
        auto_augment=None,
        interpolation='bilinear',
        mean=IMAGENET_DEFAULT_MEAN,
        std=IMAGENET_DEFAULT_STD,
        crop_pct=None,
        tf_preprocessing=False,
        re_prob=0.,
        re_mode='const',
        re_count=1,
        re_split=False,
        num_aug_splits=0,
    ):
    
    re_num_splits = 0
    if re_split:
        # apply RE to second half of batch if no aug split otherwise line up with aug split
        re_num_splits = num_aug_splits or 2
        
    transform = create_transform(
        img_size,
        is_training=is_training,
        use_prefetcher=use_prefetcher,
        no_aug=no_aug,
        scale=scale,
        ratio=ratio,
        hflip=hflip,
        vflip=vflip,
        color_jitter=color_jitter,
        auto_augment=auto_augment,
        interpolation=interpolation,
        mean=mean,
        std=std,
        crop_pct=crop_pct,
        tf_preprocessing=tf_preprocessing,
        re_prob=re_prob,
        re_mode=re_mode,
        re_count=re_count,
        re_num_splits=re_num_splits,
        separate=num_aug_splits > 0,
    )

    return transform, use_prefetcher

class PILTransformWrapper:
    def __init__(self, transform, repeat_aug=1, use_prefetcher=False):
        self.transform = transform
        self.repeat_aug = repeat_aug
        self.use_prefetcher = use_prefetcher

    def __call__(self, pil_image):
        # conver to RGB if not already there
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        
        # Apply the transform multiple times
        imgs = []
        for _ in range(self.repeat_aug):
            ximg = self.transform(pil_image)
            if self.use_prefetcher:
                ximg = torch.from_numpy(ximg) if not isinstance(ximg, torch.Tensor) else ximg
            imgs.append(ximg)

        # stack the images in dim=0
        return torch.stack(imgs, dim=0)

class LabelTransform:
    def __init__(self, repeat_aug=1):
        self.repeat_aug = repeat_aug
        
    def __call__(self, label):
        # Convert the integer to a PyTorch tensor
        label_tensor = torch.tensor(label, dtype=torch.long)

        # add a batch dim and repeat based on the aug
        return label_tensor.unsqueeze(0).repeat(self.repeat_aug, 1)

class TorchDataModule(pl.LightningDataModule):
    def __init__(self, dataset_name, batch_size, train=None, validation=None, test=None, 
                 num_workers=0, multinode=True, pin_memory=False, seed=21, **kwargs):
        super().__init__()
        self.dataset_name = dataset_name
        self.batch_size = batch_size
        self.train_config = train
        self.val_config = validation
        self.test_config = test
        self.num_workers = num_workers
        self.multinode = multinode
        self.pin_memory = pin_memory
        self.seed = seed  # Seed for deterministic behavior in validation splitting
        self.kwargs = kwargs

        # Get dataset class from registry
        self.dataset_class = DATASET_REGISTRY.get(dataset_name)
        if not self.dataset_class:
            raise ValueError(f"Dataset '{dataset_name}' not found in the registry.")

    def prepare_data(self):
        """ Download the dataset if necessary """
        dataset_instance = self.dataset_class()
        dataset_instance.setup(seed=self.seed)

    def make_loader(self, dataset_config, train=True, test=False):
        """ Create the DataLoader for train/validation/test based on dataset_config """
        dataset_instance = self.dataset_class()

        # Create appropriate dataset (train, val, or test)
        if train:
            dataset = dataset_instance.create_train(self.batch_size)
        elif test:
            dataset = dataset_instance.create_test(self.batch_size)
        else:
            dataset = dataset_instance.create_val(self.batch_size)

        # Apply custom repetition if necessary
        repeats = dataset_config.get('repeat', 1)
        repeat_aug = dataset_config.get('repeat_aug', 1)
        transform_config = dataset_config.get("transforms", {})
        force_no_train = dataset_config.get("force_no_train", False)
        if force_no_train:
            train = False
        shuffle = train

        # construct the image transform
        image_transforms, use_prefetcher = create_loader(**transform_config, is_training=train)

        # Wrap in RepeatedDataset to handle repetition and transformations
        dataset = RepeatedDataset(dataset, 
                                  image_transform=PILTransformWrapper(image_transforms, repeat_aug=repeat_aug, use_prefetcher=use_prefetcher),
                                  label_transform=LabelTransform(repeat_aug=repeat_aug), 
                                  repeats=repeats)

        # Create DataLoader
        if self.multinode:
            sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=shuffle)
        else:
            sampler = None

        # compute the effective batch size
        effective_batchsize = int(math.ceil(self.batch_size/repeat_aug))
        # only need to set clipping if we will have extra elements due to repeat_aug. this slows down loading
        # so it should only be set if absolutely needed
        clip_size = None if (effective_batchsize == self.batch_size//repeat_aug) else self.batch_size
        
        return DataLoader(dataset, batch_size=effective_batchsize, 
                          shuffle=(train and sampler is None),
                          sampler=sampler, num_workers=self.num_workers, 
                          pin_memory=self.pin_memory,
                          collate_fn=partial(tuple_collation_fn, cat_tensors=True, batch_size=clip_size)
                         )

    def train_dataloader(self):
        return self.make_loader(self.train_config, train=True, test=False)

    def val_dataloader(self):
        return self.make_loader(self.val_config, train=False, test=False)

    def test_dataloader(self):
        return self.make_loader(self.test_config, train=False, test=True)

