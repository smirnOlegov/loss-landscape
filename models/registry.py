import cifar10.model_loader
import timm

from .adapters import apply_lora
from .layer_cycling import LayerCyclingWrapper
from .quantized import quantize_dynamic_linear


DATASET_NUM_CLASSES = {
    "cifar10": 10,
    "cifar100": 100,
    "svhn": 10,
    "fashionmnist": 10,
    "tinyimagenet": 200,
    "imagenet100": 100,
}

LEGACY_CIFAR_MODELS = {"vgg9", "resnet20", "resnet32", "resnet44", "resnet56", "resnet110", "wrn", "densenet"}
TIMM_PREFIXES = ("vit_", "swin_", "deit_")


def load(
    name,
    dataset="cifar10",
    checkpoint=None,
    pretrained=False,
    data_parallel=False,
    lora=None,
    quantized=False,
    layer_cycle_repeats=None,
    **kwargs
):
    dataset_key = dataset.lower().replace("-", "").replace("_", "")
    if dataset_key not in DATASET_NUM_CLASSES:
        raise ValueError("unknown dataset: %s" % dataset)

    if dataset_key == "cifar10" and name in LEGACY_CIFAR_MODELS:
        return cifar10.model_loader.load(name, checkpoint or "", data_parallel=data_parallel)

    if name.startswith(TIMM_PREFIXES):
        model = timm.create_model(
            name,
            pretrained=pretrained,
            num_classes=DATASET_NUM_CLASSES[dataset_key],
            **kwargs,
        )
        if lora:
            model = apply_lora(model, **lora)
        if quantized:
            model = quantize_dynamic_linear(model)
        if layer_cycle_repeats:
            model = LayerCyclingWrapper(model, layer_cycle_repeats)
        return model

    raise ValueError("unknown model: %s" % name)
