"""
Converts a trained train_gpt.py checkpoint into standard Hugging Face
GPT2LMHeadModel format (model.safetensors + config.json + tokenizer + model card)
and verifies numerical logit equivalence against the raw PyTorch model.
"""

import argparse
import os
import shutil
import sys
import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel, pipeline
from train_gpt import GPT, GPTConfig

TRANSPOSED = (
    "attn.c_attn.weight",
    "attn.c_proj.weight",
    "mlp.c_fc.weight",
    "mlp.c_proj.weight",
)

MODEL_CARD = """---
language:
- en
license: mit
library_name: transformers
pipeline_tag: text-generation
tags:
- gpt2
- causal-lm
- pretraining
- fineweb-edu
- pytorch
datasets:
- HuggingFaceFW/fineweb-edu
---

# GPT-2 (124M) — Pre-Trained on FineWeb-Edu (2.5B Tokens)

From-scratch PyTorch pre-training of the 124M-parameter GPT-2 architecture trained on **2.50 billion tokens** from `HuggingFaceFW/fineweb-edu` (`sample-10BT`) on a single **NVIDIA H200 NVL** Hopper GPU in **99.0 minutes**.

## Training Summary
- **Parameters:** `124,439,808` (vocab trimmed from padded `50304` back to standard GPT-2 `50257`)
- **Dataset:** `HuggingFaceFW/fineweb-edu` (`2.50B` train tokens + `100M` val tokens)
- **Steps / Batch:** `4,768` steps × `524,288` tokens/step (`B=64`, `T=1024`, `grad_accum=8`)
- **Precision:** `bfloat16` mixed precision (`torch.compile`, TF32, FlashAttention `sdpa`, Fused `AdamW`)
- **Final Validation Loss:** `3.2881` (vs. `3.2613` for OpenAI's official `gpt2` on the same `131K` FineWeb-Edu val tokens)

![Train and Validation Loss Curve](loss_curve.png)

## Quick Start

```python
from transformers import pipeline

generator = pipeline("text-generation", model="{repo_id}")
print(generator("the sky is", max_new_tokens=60, do_sample=True, top_k=50))
```

Source code & full training report: https://github.com/SWARITSHUKLA/GPT-2
"""


def convert_checkpoint(ckpt_path: str, out_dir: str, repo_id: str) -> None:
    # Ensure checkpoints pickled with __main__.GPTConfig load from any caller module
    if not hasattr(sys.modules["__main__"], "GPTConfig"):
        setattr(sys.modules["__main__"], "GPTConfig", GPTConfig)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_cfg = ckpt["config"]
    if isinstance(raw_cfg, dict):
        raw_cfg = GPTConfig(**raw_cfg)

    raw_model = GPT(raw_cfg)
    raw_model.load_state_dict(ckpt["model"])
    raw_model.eval()
    raw_sd = raw_model.state_dict()

    hf_config = GPT2Config(
        vocab_size=50257,
        n_positions=raw_cfg.block_size,
        n_embd=raw_cfg.n_embd,
        n_layer=raw_cfg.n_layer,
        n_head=raw_cfg.n_head,
        activation_function="gelu_new",
        bos_token_id=50256,
        eos_token_id=50256,
        tie_word_embeddings=True,
    )
    hf_model = GPT2LMHeadModel(hf_config)
    hf_sd = hf_model.state_dict()

    for key in list(hf_sd.keys()):
        if key.endswith(".attn.bias") or key.endswith(".attn.masked_bias"):
            continue
        if key == "lm_head.weight":
            continue
        src = raw_sd[key]
        if key == "transformer.wte.weight":
            hf_sd[key].copy_(src[:50257])
        elif any(key.endswith(w) for w in TRANSPOSED):
            assert src.t().shape == hf_sd[key].shape, (key, src.shape, hf_sd[key].shape)
            hf_sd[key].copy_(src.t())
        else:
            assert src.shape == hf_sd[key].shape, (key, src.shape, hf_sd[key].shape)
            hf_sd[key].copy_(src)

    hf_model.tie_weights()
    hf_model.eval()

    # Verify exact logit equivalence on test tokens
    test_ids = torch.tensor([[15496, 11, 314, 1101, 257, 3303, 2746]], dtype=torch.long)
    with torch.no_grad():
        raw_logits, _ = raw_model(test_ids)
        hf_logits = hf_model(test_ids).logits
        max_diff = (raw_logits[:, :, :50257] - hf_logits).abs().max().item()
    print(f"Verified logit equivalence | max_abs_diff = {max_diff:.2e}")
    assert max_diff < 1e-4, f"Logit mismatch too high: {max_diff}"

    os.makedirs(out_dir, exist_ok=True)
    hf_model.save_pretrained(out_dir, safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.save_pretrained(out_dir)

    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(MODEL_CARD.format(repo_id=repo_id))

    loss_img = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "loss_curve.png")
    if os.path.exists(loss_img):
        shutil.copy2(loss_img, os.path.join(out_dir, "loss_curve.png"))

    # Verify transformers pipeline loads and generates cleanly
    gen = pipeline("text-generation", model=out_dir, device="cpu")
    out = gen("the sky is", max_new_tokens=30, do_sample=True, top_k=50, pad_token_id=50256)
    print("Pipeline test output:", out[0]["generated_text"])


def main():
    parser = argparse.ArgumentParser(description="Export GPT-2 checkpoint to Hugging Face format")
    parser.add_argument("--ckpt", type=str, default="checkpoints/gpt2_124m_weights.pt")
    parser.add_argument("--out-dir", type=str, default="hf_export")
    parser.add_argument("--repo-id", type=str, default="SWARITSHUKLA/gpt2-124m-fineweb-edu")
    args = parser.parse_args()
    convert_checkpoint(args.ckpt, args.out_dir, args.repo_id)


if __name__ == "__main__":
    main()
