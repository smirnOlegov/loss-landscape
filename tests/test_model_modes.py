import torch
from torch import nn

from models.adapters import apply_lora
from models.layer_cycling import LayerCyclingWrapper
from models.quantized import quantize_dynamic_linear


def test_layer_cycling_wrapper_reuses_block_multiple_times():
    block = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        block.weight.fill_(2.0)
    wrapped = LayerCyclingWrapper(block, n_repeats=3)

    output = wrapped(torch.tensor([[1.0]]))

    assert output.item() == 8.0


def test_quantize_dynamic_linear_returns_eval_model():
    model = nn.Sequential(nn.Linear(2, 2), nn.ReLU())

    quantized = quantize_dynamic_linear(model)

    assert not quantized.training
    assert quantized(torch.ones(1, 2)).shape == (1, 2)


def test_apply_lora_delegates_to_peft(monkeypatch):
    calls = []
    model = nn.Linear(2, 2)

    class FakeConfig:
        def __init__(self, **kwargs):
            calls.append(("config", kwargs))

    def fake_get_peft_model(model_arg, config):
        calls.append(("model", model_arg, config))
        return "lora-model"

    monkeypatch.setattr("models.adapters.LoraConfig", FakeConfig)
    monkeypatch.setattr("models.adapters.get_peft_model", fake_get_peft_model)

    assert apply_lora(model, r=4, alpha=8, target_modules=["qkv"]) == "lora-model"
    assert calls[0][0] == "config"
    assert calls[0][1]["r"] == 4
    assert calls[0][1]["lora_alpha"] == 8
    assert calls[0][1]["target_modules"] == ["qkv"]
    assert calls[1][1] is model
