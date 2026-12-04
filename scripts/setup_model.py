"""Load the model. Other files get it with: model, tokenizer = load_model()"""

# NOTE: If training fails without internet (model.train() looks for
# 'kernels-community/rotary' online), put these two lines above the imports:
#   import os
#   os.environ["USE_HUB_KERNELS"] = "0"

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# No dropout: training must recompute exactly the probabilities used for sampling.
LORA_CONFIG = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)


def load_model(adapter=None):
    """Load Qwen. With an adapter folder, put the trained LoRA weights on top (not merged)."""
    if torch.cuda.is_available():
        device, dtype = "cuda", torch.bfloat16  # smaller numbers, to fit in 4 GB
    else:
        device, dtype = "cpu", torch.float32

    print(f"Loading {MODEL_NAME} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=dtype).to(device)
    if adapter:
        print(f"Loading the adapter from {adapter}...")
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    print("Model is ready.")
    return model, tokenizer


def add_lora(model):
    """Freeze the model and add trainable LoRA weights (kept in float32)."""
    model = get_peft_model(model, LORA_CONFIG)
    for parameter in model.parameters():
        if parameter.requires_grad:
            # In bfloat16, Adam's small updates would be rounded away.
            parameter.data = parameter.data.float()
    model.print_trainable_parameters()
    return model


if __name__ == "__main__":
    load_model()
