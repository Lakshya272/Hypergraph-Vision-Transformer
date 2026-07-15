import torchvision
from abc import ABC, abstractmethod
from torch.utils.data import Dataset, Subset
import random

# Registry to store dataset creation functions
DATASET_REGISTRY = {}

def register_dataset(name):
    """Decorator to register dataset in the registry"""
    def decorator(cls):
        DATASET_REGISTRY[name] = cls
        return cls
    return decorator
    

class BaseDataset(ABC):
    """Abstract base class for datasets, should be subclassed for each dataset."""
    
    def __init__(self, root="~/.cache/datasets/"):
        self.seed = None
        self.root = root
    
    def setup(self, seed=None):
        """Set up the dataset, including applying the seed if provided."""
        self.seed = seed if seed is not None else 21 # Save the seed for deterministic splitting
        pass

    @abstractmethod
    def create_train(self, batch_size=None):
        """Create and return the training dataset"""
        pass

    @abstractmethod
    def create_val(self, batch_size=None):
        """Create and return the validation dataset"""
        pass

    @abstractmethod
    def create_test(self, batch_size=None):
        """Create and return the test dataset"""
        pass

    def _deterministic_shuffle(self, dataset, split_size):
        """Create a deterministic shuffle of the dataset indices and return a subset."""
        if self.seed is not None:
            rng = random.Random(self.seed)
        else:
            rng = random
        indices = list(range(len(dataset)))
        rng.shuffle(indices)
        subset_indices = indices[:split_size]
        return Subset(dataset, subset_indices)

@register_dataset("CIFAR10")
class CIFAR10Dataset(BaseDataset):
    def setup(self, seed=None):
        """Download CIFAR10 dataset and set seed."""
        super().setup(seed)
        torchvision.datasets.CIFAR10(root=self.root, train=True, download=True)
        torchvision.datasets.CIFAR10(root=self.root, train=False, download=True)

    def create_train(self, batch_size=None):
        """Return the training dataset for CIFAR10 (PIL images)."""
        return torchvision.datasets.CIFAR10(root=self.root, train=True, transform=None)

    def create_val(self, batch_size=None):
        """Return a deterministic validation dataset for CIFAR10."""
        test_full = torchvision.datasets.CIFAR10(root=self.root, train=False, transform=None)
        if batch_size is None:
            return test_full
        # otherwise pull off two batch splits from test for val
        val_size = min(2 * batch_size, len(test_full))
        return self._deterministic_shuffle(test_full, val_size)

    def create_test(self, batch_size=None):
        """Return the test dataset for CIFAR10 (PIL images)."""
        return torchvision.datasets.CIFAR10(root=self.root, train=False, transform=None)


@register_dataset("CIFAR100")
class CIFAR100Dataset(BaseDataset):
    def setup(self, seed=None):
        """Download CIFAR100 dataset and set seed."""
        super().setup(seed)
        torchvision.datasets.CIFAR100(root=self.root, train=True, download=True)
        torchvision.datasets.CIFAR100(root=self.root, train=False, download=True)

    def create_train(self, batch_size=None):
        """Return the training dataset for CIFAR100 (PIL images)."""
        return torchvision.datasets.CIFAR100(root=self.root, train=True, transform=None)

    def create_val(self, batch_size=None):
        """Return a deterministic validation dataset for CIFAR100."""
        test_full = torchvision.datasets.CIFAR100(root=self.root, train=False, transform=None)
        if batch_size is None:
            return test_full
        # otherwise pull off two batch splits from test for val
        val_size = min(2 * batch_size, len(test_full))
        return self._deterministic_shuffle(test_full, val_size)

    def create_test(self, batch_size=None):
        """Return the test dataset for CIFAR100 (PIL images)."""
        return torchvision.datasets.CIFAR100(root=self.root, train=False, transform=None)

    def identity_transform(self):
        """Return an identity transform to ensure that PIL images are passed from the dataset."""
        return torchvision.transforms.Lambda(lambda x: x)  # Return image without modification
