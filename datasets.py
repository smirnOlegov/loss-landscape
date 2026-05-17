import os

import torch
from torchvision import datasets as tv_datasets
from torchvision import transforms


DATASET_STATS = {
    "cifar10": ([0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]),
    "cifar100": ([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761]),
    "svhn": ([0.4377, 0.4438, 0.4728], [0.1980, 0.2010, 0.1970]),
    "fashionmnist": ([0.2860], [0.3530]),
    "tinyimagenet": ([0.4802, 0.4481, 0.3975], [0.2302, 0.2265, 0.2262]),
    "imagenet100": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
}


def get_transforms(name, model_family="cnn", raw=False):
    name = _normalize_name(name)
    steps = []
    if model_family in ("vit", "swin", "deit"):
        steps.append(transforms.Resize((224, 224)))
    steps.append(transforms.ToTensor())
    if not raw:
        mean, std = DATASET_STATS[name]
        steps.append(transforms.Normalize(mean=mean, std=std))
    return transforms.Compose(steps)


def get_loaders(
    name,
    batch_size=128,
    root="data",
    raw=False,
    model_family="cnn",
    threads=2,
    download=True,
):
    name = _normalize_name(name)
    transform = get_transforms(name, model_family=model_family, raw=raw)

    if name == "cifar10":
        trainset = tv_datasets.CIFAR10(root=root, train=True, download=download, transform=transform)
        testset = tv_datasets.CIFAR10(root=root, train=False, download=download, transform=transform)
    elif name == "cifar100":
        trainset = tv_datasets.CIFAR100(root=root, train=True, download=download, transform=transform)
        testset = tv_datasets.CIFAR100(root=root, train=False, download=download, transform=transform)
    elif name == "svhn":
        trainset = tv_datasets.SVHN(root=root, split="train", download=download, transform=transform)
        testset = tv_datasets.SVHN(root=root, split="test", download=download, transform=transform)
    elif name == "fashionmnist":
        trainset = tv_datasets.FashionMNIST(root=root, train=True, download=download, transform=transform)
        testset = tv_datasets.FashionMNIST(root=root, train=False, download=download, transform=transform)
    elif name in ("tinyimagenet", "imagenet100"):
        train_root = os.path.join(root, "train")
        val_root = os.path.join(root, "val")
        if not os.path.isdir(train_root) or not os.path.isdir(val_root):
            label = "TinyImageNet" if name == "tinyimagenet" else "ImageNet-100"
            raise ValueError(
                "%s requires ImageFolder-style train/val directories under %s" % (label, root)
            )
        trainset = tv_datasets.ImageFolder(train_root, transform=transform)
        testset = tv_datasets.ImageFolder(val_root, transform=transform)
    else:
        raise ValueError("unknown dataset: %s" % name)

    return (
        torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=False, num_workers=threads),
        torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=threads),
    )


def _normalize_name(name):
    return name.lower().replace("-", "").replace("_", "")
