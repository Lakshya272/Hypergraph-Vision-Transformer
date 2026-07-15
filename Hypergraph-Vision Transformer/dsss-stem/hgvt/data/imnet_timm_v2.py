import webdataset as wds
import kornia
from PIL import Image
import io
import os
import math
import torchvision
from PIL import Image
import glob
import json
import random
import numpy as np
import pytorch_lightning as pl
from tqdm import tqdm
from omegaconf import OmegaConf, ListConfig
from einops import rearrange
import torch
from webdataset.handlers import warn_and_continue
import torchvision
from timm.data.transforms_factory import create_transform
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

from hgvt.util import instantiate_from_config, get_obj_from_str
from functools import partial


def load_partial_from_config(config):
    return partial(get_obj_from_str(config["target"]), **config.get("params", dict()))

def dict_collation_fn(samples, combine_tensors=True, combine_scalars=True, cat_tensors=False):
    """Take a list  of samples (as dictionary) and create a batch, preserving the keys.
    If `tensors` is True, `ndarray` objects are combined into
    tensor batches.
    :param dict samples: list of samples
    :param bool tensors: whether to turn lists of ndarrays into a single ndarray
    :returns: single sample consisting of a batch
    :rtype: dict
    """
    keys = set.intersection(*[set(sample.keys()) for sample in samples])
    batched = {key: [] for key in keys}

    for s in samples:
        [batched[key].append(s[key]) for key in batched]

    result = {}
    for key in batched:
        if isinstance(batched[key][0], (int, float)):
            if combine_scalars:
                result[key] = np.array(list(batched[key]))
        elif isinstance(batched[key][0], torch.Tensor):
            if combine_tensors:
                if cat_tensors:
                    result[key] = torch.cat(list(batched[key]), dim=0)
                else:
                    result[key] = torch.stack(list(batched[key]))
        elif isinstance(batched[key][0], np.ndarray):
            if combine_tensors:
                result[key] = np.array(list(batched[key]))
        else:
            result[key] = list(batched[key])
    return result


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

class ValidationSampler(torch.utils.data.sampler.Sampler):
    def __init__(self, data_source, num_samples):
        self.data_source = data_source
        self.num_samples = num_samples

    def __iter__(self):
        return iter(random.sample(range(len(self.data_source)), self.num_samples))

    def __len__(self):
        return self.num_samples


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

    print(f"{is_training=}, {no_aug=}, {mean=}, {std=}, {crop_pct=}, {interpolation=}")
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

    def __call__(self, byte_img):
        # Convert byte data to a PIL Image
        pil_image = Image.open(io.BytesIO(byte_img))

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
        
    def __call__(self, byte_txt):

        # Read the BytesIO buffer and decode it to a string
        label_str = byte_txt.decode('utf-8')
        
        # Convert the string to an integer   
        label_int = int(label_str)

        # Convert the integer to a PyTorch tensor
        label_tensor = torch.tensor(label_int, dtype=torch.long)

        return label_tensor.unsqueeze(0).repeat(self.repeat_aug, 1)

# Note about repeat augmentation
# typically, this is applied by interleaving the datasamples rather than duplicating pre-batch
# both serve a similar effect, however, pre-batch duplication requires that repitition be a common
# factor with the overall micro-batch size (for gradient accumulation). 
# Deit, ViG, ViHGNN, all use repeats with M=3 and a total of 300 epochs
# however, the repeat augmentation here actually means that only 1/M image are seen per epoch, therefore
# M=3 with n_epoch=300 is 100 true data epochs
# given the common factors, the options are:
# 1) use a micro-batch that is a multiple of 3 - e.g. 126
# 2) use M=2 with a micro-batch of e.g. 128 (64 unique images) and "150" epochs
# 3) use M=4 with a micro-batch of e.g. 128 (32 unique images) and "75" epochs 
#    - note that there was little gain beyond M=4

class WebDataModuleFromConfig(pl.LightningDataModule):
    def __init__(self, tar_base, batch_size, train=None, validation=None,
                 test=None, num_workers=0, multinode=True, img_size=256,
                 pin_memory=False, generate_cls=False,
                 **kwargs):
        super().__init__()
        print(f'Setting tar base to {tar_base}')
        self.generate_cls = generate_cls
        self.pin_memory = pin_memory
        self.tar_base = tar_base
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train = train
        self.validation = validation
        self.test = test
        self.multinode = multinode
        self.img_size = img_size
      

    def make_loader(self, dataset_config, train=True):
        print("<><><><>make", "train" if train else "validation",  "loader")

        shuffle = dataset_config.get('shuffle', 1)
        rp = dataset_config.get('repeat', 1)
        repeat_aug = dataset_config.get('repeat_aug', 1)
        force_no_train = dataset_config.get("force_no_train", False)
        drop_last = dataset_config.get("drop_last", True)
        if force_no_train:
            train = False
            
        if isinstance(shuffle, bool):
            shardshuffle = 1000 if shuffle else False
        else:
            shardshuffle = shuffle if shuffle > 0 else False
        
        transform_config = dataset_config.get("transforms", {})
        image_transforms, use_prefetcher = create_loader(**transform_config, is_training=train)

        transforms_config = dict()

        transform_dict = {dkey: load_partial_from_config(transforms_config[dkey])
                if transforms_config[dkey] != 'identity' else identity
                for dkey in transforms_config}
        img_key = dataset_config.get('image_key', 'jpeg')
        label_key = dataset_config.get('label_key', 'txt')
        transform_dict.update({
            img_key: PILTransformWrapper(image_transforms, repeat_aug=repeat_aug, use_prefetcher=use_prefetcher),
            label_key: LabelTransform(repeat_aug=repeat_aug)
        })

        nodesplitter = wds.shardlists.split_by_node if self.multinode else wds.shardlists.single_node_only

        tars = os.path.join(self.tar_base, dataset_config.shards)

        dset = wds.WebDataset(
                tars,
                nodesplitter=nodesplitter,
                shardshuffle=shardshuffle,
                handler=wds.warn_and_continue,
                empty_check=False
                ).repeat(rp).shuffle(shuffle)

        
        print(f'Loading webdataset with {len(dset.pipeline[0].urls)} shards.')

        
        dset = (dset
                .map_dict(**transform_dict, handler=wds.warn_and_continue)
                )

        # get the class dict path
        cls_dict_path = dataset_config.get("cls_dict_path", None)

        # if we are generating classes via the dict,
        # then we should do so in a closure
        if self.generate_cls and (cls_dict_path is not None):
            with open(cls_dict_path, 'r') as file:
                cls_dict = json.load(file)
                
            # Post-process data labels into classes
            def postprocess_cls(data):
                # we want to lookup via the key
                # validation set (test) keys look like:
                # {shard}/{file_name}
                # e.g. 00000/ILSVRC2012_val_00036577
                #
                # train set keys look like:
                # {shard}/{class}_{img_id}
                # e.g. 00014/n07734744_2255
                # 
                # therefore, we can first split the key by '/'
                # then switch on split[-1][0] == 'n'
                # if true, then split on '_' and take the first part to lookup
                # else lookup the original
                key = data['__key__'].split('/')[-1]
                if key[0] == 'n': # training set key
                    cls = cls_dict.get(key.split('_')[0], {"id": -1})["id"]
                else: # valdiation (test) set key
                    cls = cls_dict.get(key, -1)

                if isinstance(cls, int):
                    # single integer
                    assert cls != -1, f"Unable to map key={data['__key__']}"
                else:
                    # support for the imageNetRealL set
                    pass 
                
                # add the cls to the data as an int tensor
                cls_tensor = torch.tensor(cls, dtype=torch.long)

                # apply repeat augmentation in a new batch dim
                data['cls'] = cls_tensor.unsqueeze(0).repeat(repeat_aug,1)

                return data
            # end postprocess_cls
                
            
            # map the post_process function
            dset = dset.map(postprocess_cls)

        dset = dset.to_tuple(img_key, 'cls')
        
        # compute the effective batch size
        effective_batchsize = int(math.ceil(self.batch_size/repeat_aug))
        # only need to set clipping if we will have extra elements due to repeat_aug. this slows down loading
        # so it should only be set if absolutely needed
        clip_size = None if (effective_batchsize == self.batch_size//repeat_aug) else self.batch_size

        # add batching
        dset = (dset
                .batched(effective_batchsize, partial=False, 
                    collation_fn=partial(tuple_collation_fn, cat_tensors=True, batch_size=clip_size))
                )
            
        num_workers = dataset_config.get('num_workers', self.num_workers)
        loader = wds.WebLoader(dset, batch_size=None, shuffle=False,
                               pin_memory=self.pin_memory,
                               num_workers=num_workers)

        return loader

    def train_dataloader(self):
        return self.make_loader(self.train)

    def val_dataloader(self):
        return self.make_loader(self.validation, train=False)

    def test_dataloader(self):
        print("test_dataloader")
        return self.make_loader(self.test, train=False)
