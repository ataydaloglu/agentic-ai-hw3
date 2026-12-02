"""Load the model. Other files get it with: model, tokenizer = load_model()"""

# NOTE: If training fails without internet (model.train() looks for
# 'kernels-community/rotary' online), put these two lines above the imports:
#   import os
#   os.environ["USE_HUB_KERNELS"] = "0"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


def load_model():
    if torch.cuda.is_available():
        device, dtype = "cuda", torch.bfloat16  # smaller numbers, to fit in 4 GB
    else:
        device, dtype = "cpu", torch.float32

    print(f"Loading {MODEL_NAME} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=dtype).to(device)
    model.eval()
    print("Model is ready.")
    return model, tokenizer


if __name__ == "__main__":
    load_model()
