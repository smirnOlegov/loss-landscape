from peft import LoraConfig, get_peft_model


def apply_lora(model, r=8, alpha=16, dropout=0.0, target_modules=None):
    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
    )
    return get_peft_model(model, config)
