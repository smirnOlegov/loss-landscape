import torch


def quantize_dynamic_linear(model, dtype=torch.qint8):
    model.eval()
    supported = [engine for engine in torch.backends.quantized.supported_engines if engine != "none"]
    if torch.backends.quantized.engine == "none":
        if not supported:
            raise RuntimeError("dynamic quantization requires a supported torch quantized engine")
        torch.backends.quantized.engine = "qnnpack" if "qnnpack" in supported else supported[0]
    return torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=dtype)
