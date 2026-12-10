# GPT-2 (124M) — Pre-Training Report on FineWeb-Edu (2.5B Tokens)

From-scratch PyTorch implementation and Chinchilla-optimal pre-training of **GPT-2 (124M)** trained on **2.50 billion tokens** from `HuggingFaceFW/fineweb-edu` (`sample-10BT`) using a single **NVIDIA H200 NVL** GPU in **99.0 minutes**, reaching a final validation loss of **`3.2881`** (beating the `3.29` GPT-2 124M FineWeb-Edu benchmark).

**Hugging Face Weights:** [`SWARITSHUKLA/gpt2-124m-fineweb-edu`](https://huggingface.co/SWARITSHUKLA/gpt2-124m-fineweb-edu) (`model.safetensors` + 8-bit `onnx/model_quantized.onnx`)  
**Live Browser Demo:** [swaritshukla.me/gpt2](https://swaritshukla.me/gpt2) · [Hugging Face Static Space](https://huggingface.co/spaces/SWARITSHUKLA/gpt2-124m-fineweb-edu-demo)

---

## Key Results Summary

| Metric | Value |
| :--- | :--- |
| **Model Parameters** | `124,475,904` (`124.5M`, tied token embeddings & LM head) |
| **Training Dataset** | `HuggingFaceFW/fineweb-edu` (`sample/10BT`: `2,500,000,000` train + `100,000,000` val tokens) |
| **Tokens Trained** | `2,499,805,184` tokens (`4,768` steps × `524,288` tokens/step, ~20× Chinchilla ratio) |
| **Hardware** | `1× NVIDIA H200 NVL` (`141 GB` HBM3e, `4.8 TB/s`, `600W` TDP, CUDA `12.8` / Driver `580.173.02`) |
| **Precision & Optimizations** | `torch.bfloat16` mixed precision, `torch.compile`, TF32, FlashAttention (`sdpa`), Fused `AdamW` |
| **Total Training Time** | **99.0 minutes** (`1h 39m`, including per-step validation evaluation) |
| **Median Throughput** | **`429,821` tokens/sec** (`~1.22 s/step`, `98–99%` GPU utilization, `586–593 W`) |
| **Final Validation Loss** | **`3.2881`** (down from `10.9393` at step `0`) |

---

## Train & Validation Loss Curve

Validation loss was evaluated after **every single training iteration** (`--eval-interval 1 --eval-steps 2`, `131,072` fixed validation tokens per step, ~8% runtime overhead using cached zero-disk-reload shard access in `DataLoaderLite.reset()`).

![GPT-2 124M Train and Validation Loss Curve](assets/loss_curve.png)

### Milestone Progression (from Saved Checkpoints & Logs)

| Checkpoint / Step | Elapsed Time | Tokens Seen | Train Loss | Val Loss | Learning Rate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Step `0` | `0.5 min` (`32.6s`, w/ compile) | `0.52M` | `10.9365` | `10.9393` | `4.00e-06` |
| Step `714` | `15.0 min` | `374.87M` | `4.2197` | `4.2149` | `5.80e-04` |
| Step `1,439` | `30.0 min` | `754.97M` | `3.5393` | `3.7045` | `5.03e-04` |
| Step `2,165` | `45.0 min` | `1.14B` | `3.5387` | `3.5183` | `3.84e-04` |
| Step `2,892` | `60.0 min` | `1.52B` | `3.5188` | `3.4152` | `2.52e-04` |
| Step `3,615` | `75.0 min` | `1.90B` | `3.3583` | `3.3409` | `1.39e-04` |
| Step `4,340` | `90.1 min` | `2.28B` | `3.3053` | `3.3039` | `7.14e-05` |
| **Step `4,767` (Final)** | **`99.0 min`** | **`2.50B`** | **`3.4049`** | **`3.2881`** | **`6.00e-05`** |

---

## Comparison with Original OpenAI GPT-2 (124M)

Both models share the exact same 12-layer Transformer decoder architecture (`n_layer=12`, `n_head=12`, `n_embd=768`, `block_size=1024`). Both checkpoints were evaluated locally on the exact same held-out **FineWeb-Edu validation shard** (`edufineweb_val_000000.npy`) with identical settings (`B=4, T=1024`, `bfloat16` autocast):

| Dimension | **Our GPT-2 (124M)** | **Original OpenAI GPT-2 (`gpt2`)** |
| :--- | :--- | :--- |
| **Parameters** | `124,475,904` | `124,439,808` |
| **Vocabulary Size** | `50,304` *(padded to multiple of 128 for Tensor Cores)* | `50,257` |
| **Pre-Training Corpus** | `HuggingFaceFW/fineweb-edu` (`2.50B` educational web tokens) | `WebText` (`~40 GB` text, ~`8–9B` tokens from Reddit links) |
| **Tokens Seen** | **`2.50B` tokens** (Chinchilla-optimal `20×` params, 1 epoch) | Multi-epoch over WebText (significantly more compute/tokens) |
| **Precision & Stack** | PyTorch `2.11` (`bfloat16`, `torch.compile`, `sdpa`, Fused `AdamW`) | 2019 TensorFlow (`FP32` / TPU v3 pod) |
| **Training Time** | **99.0 minutes** (`1× NVIDIA H200 NVL`) | Days on multi-chip Cloud TPU infrastructure |
| **FineWeb-Edu Val Loss (`131,072` tok)** | **`3.2878`** *(PPL `26.78`)* | **`3.2613`** *(PPL `26.08`)* |
| **FineWeb-Edu Val Loss (`524,288` tok)** | **`3.3075`** *(PPL `27.32`)* | **`3.2589`** *(PPL `26.02`)* |

### Key Takeaways from the Comparison
1. **Within `0.026–0.049` cross-entropy loss on 1 epoch (`2.5B` tokens):** Despite seeing only **2.5 billion tokens** in under **100 minutes** on a single GPU, our model reaches nearly the same FineWeb-Edu perplexity as OpenAI's official multi-epoch checkpoint (`26.78` vs. `26.08` on `131K` tokens; `27.32` vs. `26.02` on `524K` tokens).
2. **Cleaner educational output style:** Because FineWeb-Edu filters out noisy web boilerplate, our model produces clean educational prose, whereas OpenAI's WebText checkpoint occasionally leaks raw HTML/JS/Wikipedia UI tokens when prompted neutrally.

#### Side-by-Side Sample Completions (`top_k=50`, `seed=42`, `max_len=55`)

* **Prompt: `"the sky is"`**
  * **Ours:** `the sky is the moon, and the moon is the sun.\nThe second planet in our image is Pluto, which is the name of the third moon, which is a group of stars, and which we use to determine their location.<|endoftext|>There are two types of diabetes`
  * **OpenAI GPT-2:** `the sky is blue"]); }\n\nSee also\n\nWikipedia<|endoftext|>Still loading...\n\nA B C D E F G H I J K L M N O P Q R S T U V W X Y Z AA AB AC AD AE AF AG AH AI`

* **Prompt: `"Hello, I am an elephant"`**
  * **Ours:** `Hello, I am an elephant.\nSo I am a mother elephant, so I am a mother elephant, my son, and I am a dad.\nAnd that is my problem. When I was studying at a public school, and a mother was not being able to`
  * **OpenAI GPT-2:** `Hello, I am an elephant.\n\n"I am standing at a bridge with a dead elephant in front of me, but I didn't believe those people, they were all saying it," he said.\n\nBut as he approached one, he felt pain. "`

---

## Hardware Report, Proof & Limitations

### Why NVIDIA H200 NVL & Recorded Constraints
* **Cloud availability limitation:** Due to regional cloud availability during provisioning, we ran on a single **NVIDIA H200 NVL** (`141 GB` HBM3e, `₹285/hr` GPU + `₹1.38/hr` storage). An **H100** (or 24–32 GB RTX 4090/5090) would also fit this 124M workload, and **~62% of the H200's VRAM remained unused** (`54.4 GB / 143.8 GB`, `38%`) because `B=64, T=1024` already saturated GPU compute at **`98–99%` utilization** and **`586–593 W / 600 W`** power draw.
* **Where H200 NVL outperformed H100 PCIe/NVL:** While H200 NVL and H100 NVL share the same Hopper compute die (`835` TFLOPS dense BF16), the H200 NVL's **`4.8 TB/s` HBM3e bandwidth** (vs. `2.0 TB/s` on H100 PCIe / `3.9 TB/s` on H100 NVL) directly accelerates memory-bandwidth-bound layers like `LayerNorm`, `GELU`, fused `AdamW` updates, and the `(64, 1024, 50304)` cross-entropy logits tensor (`~6.6 GB` `bf16` / `~13.2 GB` `fp32`), while its **`600W` TDP** prevented the power throttling seen on `350–400W` H100 PCIe/NVL cards.

### Verified H200 Hardware & Execution Captures
*(Rendered from captured SSH logs stored in [`assets/gpu_proof.txt`](assets/gpu_proof.txt), `checkpoints/terminal_capture_iter6.txt`, and `checkpoints/train.log`.)*

![H200 NVL Hardware and Live Training Proof](assets/h200_terminal_gpu_proof.png)

![H200 NVL Final Steps and Weight Save](assets/h200_terminal_completion.png)

---

## Architecture & Training Details

* **Model ([`train_gpt.py`](train_gpt.py)):**
  * `GPTConfig(block_size=1024, vocab_size=50304, n_layer=12, n_head=12, n_embd=768)`
  * Pre-norm Transformer blocks (`LayerNorm` → `CausalSelfAtenttion` via `F.scaled_dot_product_attention(..., is_causal=True)` → residual, `LayerNorm` → 4× `MLP` with `GELU(approximate='tanh')` → residual)
  * Tied token embedding and output projection weights (`wte.weight = lm_head.weight`)
  * GPT-2 initialization (`std=0.02`, residual projections scaled by `(2 * n_layer)**-0.5`)
* **Optimization & Schedule:**
  * Effective batch size: `524,288` tokens (`B=64`, `T=1024`, `grad_accum_steps=8`)
  * Optimizer: Fused `AdamW` (`lr` cosine decay `6e-4` → `6e-5` after `150` warmup steps, `betas=(0.9, 0.95)`, `weight_decay=0.1` on `>=2D` tensors, global grad norm clipped at `1.0`)
  * Precision: `torch.bfloat16` `autocast` with `torch.set_float32_matmul_precision("high")` (TF32) and `torch.compile`
* **Dataset Preparation ([`prepare_fineweb.py`](prepare_fineweb.py)):**
  * Streams `HuggingFaceFW/fineweb-edu` (`sample/10BT`) one Parquet shard at a time (`HF_HUB_DISABLE_XET=1`), tokenizes across parallel workers using `tiktoken` (`gpt2`) with `<|endoftext|>` (`50256`) document delimiters, saves `uint16` `.npy` shards (`1` val shard = `100M` tokens, `25` train shards = `2.50B` tokens), and cleans temporary Parquet files immediately.

---

## Repository Structure

```text
.
├── train_gpt.py           # GPT-2 124M architecture, FineWeb shard loader, CUDA/MPS training loop & sampling
├── prepare_fineweb.py     # Downloads & tokenizes 2.5B train + 100M val FineWeb-Edu uint16 .npy shards
├── export_hf.py           # Converts checkpoint to Hugging Face GPT2LMHeadModel (model.safetensors)
├── deploy_hf.py           # Uploads HF model repo and Gradio Space
├── hf_space/              # Gradio demo app (app.py, requirements.txt, README.md)
├── assets/
│   ├── loss_curve.png                 # Full & zoomed train/val loss curve across 4,768 steps
│   ├── h200_terminal_gpu_proof.png    # Captured GPU proof & live nvidia-smi at 99% util / 593W
│   ├── h200_terminal_completion.png   # Startup, final steps (4757–4767), checkpoint save & samples
│   └── gpu_proof.txt                  # Raw PyTorch CUDA & nvidia-smi system capture
├── lmao.ipynb             # Initial GPT-2 weight & tokenization exploration notebook
├── GPT-2.pdf              # Original GPT-2 paper reference
└── checkpoints/           # Local gitignored weights (gpt2_124m_weights.pt, 15-min snapshots, metrics.csv)
```

---

## Reproducing & Running Inference

### 1. Prepare Dataset (`~5.2 GB` final `.npy` shards)
```bash
pip install torch tiktoken numpy tqdm huggingface_hub pyarrow
python prepare_fineweb.py
```

### 2. Pre-Train GPT-2 (124M)
```bash
# Single GPU (e.g. H200 / H100 / 32GB+ VRAM)
python train_gpt.py --batch-size 64 --eval-interval 1 --eval-steps 2 --save-every-minutes 15

# For 24 GB GPUs (RTX 3090 / 4090 / L4), use default --batch-size 16 (grad_accum=32)
python train_gpt.py
```

### 3. Run Inference from Hugging Face Hub or Local Weights
```python
from transformers import pipeline

generator = pipeline("text-generation", model="SWARITSHUKLA/gpt2-124m-fineweb-edu")
print(generator("the sky is", max_new_tokens=60, do_sample=True, top_k=50))
```

Or load directly from the raw PyTorch checkpoint (`checkpoints/gpt2_124m_weights.pt`):
```python
import torch
import torch.nn.functional as F
import tiktoken
from train_gpt import GPT, GPTConfig

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
ckpt = torch.load("checkpoints/gpt2_124m_weights.pt", map_location="cpu", weights_only=False)
cfg = ckpt["config"] if not isinstance(ckpt["config"], dict) else GPTConfig(**ckpt["config"])

model = GPT(cfg)
model.load_state_dict(ckpt["model"])
model.to(device).eval()

enc = tiktoken.get_encoding("gpt2")
tokens = torch.tensor(enc.encode("the sky is"), dtype=torch.long).unsqueeze(0).to(device)
for _ in range(50):
    with torch.no_grad():
        logits, _ = model(tokens)
        probs = F.softmax(logits[:, -1, :].float(), dim=-1)
        topk_p, topk_i = torch.topk(probs, 50, dim=-1)
        next_tok = torch.gather(topk_i, -1, torch.multinomial(topk_p, 1))
        tokens = torch.cat((tokens, next_tok), dim=1)

print(enc.decode(tokens[0].tolist()))
```
