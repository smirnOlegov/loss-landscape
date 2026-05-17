from torch import nn

import model_loader
from models.registry import load


def test_timm_model_registry_delegates_to_timm_create_model(monkeypatch):
    calls = []

    def fake_create_model(name, pretrained=False, num_classes=1000, **kwargs):
        calls.append((name, pretrained, num_classes, kwargs))
        return nn.Linear(4, num_classes)

    monkeypatch.setattr("models.registry.timm.create_model", fake_create_model)

    model = load("vit_tiny_patch16_224", dataset="cifar100", pretrained=True)

    assert isinstance(model, nn.Linear)
    assert calls == [("vit_tiny_patch16_224", True, 100, {})]


def test_model_registry_rejects_unknown_model():
    try:
        load("definitely_missing_model", dataset="cifar10")
    except ValueError as exc:
        assert "unknown model" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_legacy_model_loader_falls_back_to_registry_for_timm(monkeypatch):
    monkeypatch.setattr(
        "model_loader.load_registered",
        lambda name, dataset, checkpoint, data_parallel=False: (name, dataset, checkpoint, data_parallel),
    )

    assert model_loader.load("cifar10", "vit_tiny_patch16_224", "") == (
        "vit_tiny_patch16_224",
        "cifar10",
        "",
        False,
    )
