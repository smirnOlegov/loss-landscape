import pytest
from torchvision import transforms

import datasets


def test_get_transforms_uses_vit_image_size_without_augmentation():
    transform = datasets.get_transforms("cifar10", model_family="vit", raw=False)

    assert isinstance(transform, transforms.Compose)
    assert any(isinstance(step, transforms.Resize) for step in transform.transforms)
    assert not any(
        isinstance(step, (transforms.RandomCrop, transforms.RandomHorizontalFlip))
        for step in transform.transforms
    )


def test_imagenet100_requires_existing_user_supplied_path(tmp_path):
    with pytest.raises(ValueError, match="ImageNet-100"):
        datasets.get_loaders("imagenet100", root=str(tmp_path / "missing"), download=False)
