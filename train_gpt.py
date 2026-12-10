import argparse
from contextlib import nullcontext
import csv
from dataclasses import dataclass
import inspect
import math
import os
import subprocess
import time
import numpy as np
import tiktoken
import torch
import torch.nn as nn
from torch.nn import functional as F

class CausalSelfAtenttion(nn.Module):
    
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0 
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.register_buffer('bias', torch.tril(torch.ones(config.block_size, config.block_size)
                                            .view(1,1,config.block_size,config.block_size))) 
        
    def forward(self, x):
        B,T,C = x.size()
        qkv = self.c_attn(x)
        q,k,v = qkv.split(self.n_embd, dim = 2)
        k = k.view(B,T,self.n_head, C // self.n_head).transpose(1,2)
        q = q.view(B,T,self.n_head, C // self.n_head).transpose(1,2)
        v = v.view(B,T,self.n_head, C // self.n_head).transpose(1,2)

        # att = (q@k.transpose(-2,-1)) * (1.0 / math.sqrt(k.size(-1)))
        # att = att.masked_fill(self.bias[:,:,:T,:T]== 0, float('-inf'))
        # att = F.softmax(att,dim = -1)
        # y = att @ v
        y = F.scaled_dot_product_attention(q,k,v, is_causal = True) #flaash attention doesnt exist on mps lmao
        y = y.transpose(1, 2).contiguous().view(B,T,C)
        y = self.c_proj(y)
        return y

class MLP(nn.Module):
    
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate = 'tanh')
        self.c_proj = nn.Linear(4* config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x 

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAtenttion(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp  = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x 

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768

class GPT(nn.Module):

    def __init__(self,config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            h   = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias = False)

        self.transformer.wte.weight = self.lm_head.weight #this saves us the number of parameters too

        #init params
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module,nn.Linear):
            std = 0.02
            if hasattr(module, 'NANOGPT_SCALE_INIT'):
                std*= (2* self.config.n_layer) **-0.5
            torch.nn.init.normal_(module.weight, mean = 0.0, std = std)

            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean = 0.0, std = 0.02)

    def forward(self, idx,targets = None):
        B, T  = idx.size()
        assert T<= self.config.block_size, f"Cannot forward sequence of length {T}, block size is only {self.config.block_size}"
        pos = torch.arange(0,T, dtype = torch.long, device = idx.device)
        pos_embd = self.transformer.wpe(pos)
        tok_embd = self.transformer.wte(idx)
        x        = tok_embd + pos_embd 
        for block in self.transformer.h: 
            x = block(x)
        
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss 
        

    @classmethod
    def from_pretrained(cls, model_type):
        """Loads pretrained GPT-2 model weights from huggingface"""
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, device):
        # start with all of the candidate parameters (that require grad)
        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}

        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]

        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]

        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)

        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")

        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and 'cuda' in device

        print(f"using fused AdamW: {use_fused}")

        optimizer = torch.optim.AdamW(
            optim_groups,
            lr=learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=use_fused
        )

        return optimizer

def load_tokens(filename):
    npt = np.load(filename)
    return npt.astype(np.uint16, copy=False)


class DataLoaderLite:
    def __init__(self, B, T, data_root="edu_fineweb2.5B", split="train"):
        self.B = B
        self.T = T
        assert split in {"train", "val"}

        if not os.path.isdir(data_root):
            raise FileNotFoundError(
                f"Data directory '{data_root}' not found. Run 'python prepare_fineweb.py' first."
            )

        shards = [s for s in os.listdir(data_root) if split in s and s.endswith(".npy")]
        shards = sorted(shards)
        shards = [os.path.join(data_root, s) for s in shards]
        assert len(shards) > 0, f"no {split} shards found in {data_root}"
        self.shards = shards
        print(f"found {len(shards)} shards for split {split}")
        self.reset()

    def reset(self):
        if getattr(self, "current_shard", None) != 0 or getattr(self, "tokens", None) is None:
            self.current_shard = 0
            self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_position = 0

    def next_batch(self):
        B, T = self.B, self.T
        buf_np = self.tokens[self.current_position : self.current_position + B * T + 1]
        buf = torch.from_numpy(buf_np.astype(np.int64))
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)
        self.current_position += B * T
        if self.current_position + (B * T + 1) > len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.shards)
            self.tokens = load_tokens(self.shards[self.current_shard])
            self.current_position = 0
        return x, y


def main():
    parser = argparse.ArgumentParser(description="Pre-train GPT-2 (124M) on FineWeb-Edu shards")
    parser.add_argument("--data-dir", type=str, default="edu_fineweb2.5B")
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    parser.add_argument("--total-batch-size", type=int, default=524288)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--max-steps", type=int, default=4768, help="~2.5B tokens at 524,288 tokens/step")
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--eval-interval", type=int, default=1, help="Run validation every N steps (default: every step)")
    parser.add_argument("--eval-steps", type=int, default=2, help="Validation micro-batches per eval (2 at B=64 keeps overhead ~8%%)")
    parser.add_argument("--save-interval", type=int, default=0, help="Optional step-based checkpoint interval (0 = disabled)")
    parser.add_argument("--save-every-minutes", type=float, default=15.0, help="Save weights every N minutes (default: 15)")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile on CUDA")
    args = parser.parse_args()

    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    print(f"using device: {device}")

    torch.manual_seed(42)
    if device == "cuda":
        torch.cuda.manual_seed(42)
    elif device == "mps":
        torch.mps.manual_seed(42)

    total_batch_size = args.total_batch_size
    B = args.batch_size
    T = args.seq_len
    assert total_batch_size % (B * T) == 0, "total_batch_size must be divisible by B * T"
    grad_accum_steps = total_batch_size // (B * T)
    print(f"total desired batch size: {total_batch_size}")
    print(f"=> calculated gradient accumulation steps: {grad_accum_steps}")

    train_loader = DataLoaderLite(B=B, T=T, data_root=args.data_dir, split="train")
    val_loader = DataLoaderLite(B=B, T=T, data_root=args.data_dir, split="val")

    if device == "cuda":
        torch.set_float32_matmul_precision("high")

    raw_model = GPT(GPTConfig(vocab_size=50304))
    raw_model.to(device)
    use_compile = (device == "cuda") and not args.no_compile
    model = torch.compile(raw_model) if use_compile else raw_model

    if device == "cuda":
        autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        autocast_ctx = torch.autocast(device_type="cuda", dtype=autocast_dtype)
    elif device == "mps":
        autocast_dtype = torch.bfloat16
        autocast_ctx = torch.autocast(device_type="mps", dtype=autocast_dtype)
    else:
        autocast_dtype = torch.float32
        autocast_ctx = nullcontext()
    print(f"autocast dtype: {autocast_dtype} | torch.compile: {use_compile}")

    def sync_device():
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()

    max_lr = 6e-4
    min_lr = max_lr * 0.1
    warmup_steps = args.warmup_steps
    max_steps = args.max_steps

    def get_lr(it):
        if it < warmup_steps:
            return max_lr * (it + 1) / warmup_steps
        if it >= max_steps:
            return min_lr
        decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
        assert 0 <= decay_ratio <= 1
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return min_lr + coeff * (max_lr - min_lr)

    optimizer = raw_model.configure_optimizers(weight_decay=0.1, learning_rate=max_lr, device=device)
    os.makedirs(args.out_dir, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else device
    proof_path = os.path.join(args.out_dir, "gpu_proof.txt")
    with open(proof_path, "w", encoding="utf-8") as pf:
        pf.write(f"timestamp_utc: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        pf.write(f"device: {device}\n")
        pf.write(f"gpu_name: {gpu_name}\n")
        pf.write(f"torch_version: {torch.__version__}\n")
        pf.write(f"cuda_version: {torch.version.cuda}\n")
        pf.write(f"autocast_dtype: {autocast_dtype}\n")
        pf.write(f"batch_size: {B}, seq_len: {T}, grad_accum_steps: {grad_accum_steps}, total_batch_size: {total_batch_size}\n")
        if device == "cuda":
            props = torch.cuda.get_device_properties(0)
            pf.write(f"device_properties: {props}\n\n")
            try:
                pf.write(subprocess.check_output(["nvidia-smi"], text=True))
            except Exception as e:
                pf.write(f"nvidia-smi error: {e}\n")
    print(f"wrote GPU proof to {proof_path}")

    metrics_path = os.path.join(args.out_dir, "metrics.csv")
    metrics_file = open(metrics_path, "w", newline="", encoding="utf-8")
    metrics_writer = csv.writer(metrics_file)
    metrics_writer.writerow(
        ["step", "tokens_seen", "elapsed_sec", "train_loss", "val_loss", "lr", "grad_norm", "dt_ms", "tok_per_sec"]
    )
    metrics_file.flush()

    def atomic_save(payload, dest_path):
        tmp_path = dest_path + ".tmp"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, dest_path)

    train_start_time = time.time()
    last_save_time = train_start_time
    last_val_loss = None

    for step in range(max_steps):
        t0 = time.time()
        last_step = (step == max_steps - 1)

        if args.eval_interval > 0 and (step % args.eval_interval == 0 or last_step):
            model.eval()
            val_loader.reset()
            with torch.no_grad():
                val_loss_accum = 0.0
                for _ in range(args.eval_steps):
                    x, y = val_loader.next_batch()
                    x, y = x.to(device), y.to(device)
                    with autocast_ctx:
                        _, loss = model(x, y)
                    val_loss_accum += (loss / args.eval_steps).item()
            last_val_loss = val_loss_accum

        model.train()
        optimizer.zero_grad()
        loss_accum = 0.0
        for micro_step in range(grad_accum_steps):
            x, y = train_loader.next_batch()
            x, y = x.to(device), y.to(device)
            with autocast_ctx:
                logits, loss = model(x, y)
            loss = loss / grad_accum_steps
            loss_accum += loss.detach().item()
            loss.backward()

        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = get_lr(step)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        optimizer.step()
        sync_device()

        t1 = time.time()
        dt = t1 - t0
        tokens_processed = B * T * grad_accum_steps
        tok_per_sec = tokens_processed / dt
        tokens_seen = (step + 1) * tokens_processed
        elapsed_sec = t1 - train_start_time
        val_str = f"{last_val_loss:.4f}" if last_val_loss is not None else "n/a"
        print(
            f"step {step:5d} | train_loss: {loss_accum:.6f} | val_loss: {val_str} | lr: {lr:.4e} | "
            f"norm: {norm:.4f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:.2f}"
        )
        metrics_writer.writerow(
            [
                step,
                tokens_seen,
                f"{elapsed_sec:.2f}",
                f"{loss_accum:.6f}",
                f"{last_val_loss:.6f}" if last_val_loss is not None else "",
                f"{lr:.6e}",
                f"{float(norm):.6f}",
                f"{dt * 1000:.2f}",
                f"{tok_per_sec:.2f}",
            ]
        )
        metrics_file.flush()

        due_time_save = (
            args.save_every_minutes > 0
            and (t1 - last_save_time) >= args.save_every_minutes * 60.0
            and not last_step
        )
        due_step_save = (
            args.save_interval > 0 and step > 0 and step % args.save_interval == 0 and not last_step
        )
        if due_time_save or due_step_save:
            payload = {
                "model": raw_model.state_dict(),
                "config": raw_model.config,
                "step": step,
                "tokens_seen": tokens_seen,
                "lr": lr,
                "train_loss": loss_accum,
                "val_loss": last_val_loss,
                "gpu_name": gpu_name,
            }
            ckpt_path = os.path.join(args.out_dir, f"model_{step:05d}.pt")
            atomic_save(payload, ckpt_path)
            last_save_time = t1
            print(f"saved periodic checkpoint to {ckpt_path}")

    metrics_file.close()

    final_weights_path = os.path.join(args.out_dir, "gpt2_124m_weights.pt")
    final_payload = {
        "model": raw_model.state_dict(),
        "config": raw_model.config,
        "step": max_steps - 1,
        "tokens_seen": max_steps * B * T * grad_accum_steps,
        "lr": lr,
        "train_loss": loss_accum,
        "val_loss": last_val_loss,
        "gpu_name": gpu_name,
    }
    atomic_save(final_payload, final_weights_path)
    print(f"saved final model weights to {final_weights_path}")

    # Sample generation using uncompiled raw_model to avoid recompilation per token length
    num_return_sequences = 5
    max_length = 30
    raw_model.eval()
    enc = tiktoken.get_encoding("gpt2")
    tokens = enc.encode("Hello, I'm a language model,")
    tokens = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).repeat(num_return_sequences, 1)
    xgen = tokens.to(device)

    sample_rng = torch.Generator(device=device)
    sample_rng.manual_seed(42)
    while xgen.size(1) < max_length:
        with torch.no_grad():
            with autocast_ctx:
                logits, _ = raw_model(xgen)
            logits = logits[:, -1, :].float()
            probs = F.softmax(logits, dim=-1)
            topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)
            ix = torch.multinomial(topk_probs, 1, generator=sample_rng)
            xcol = torch.gather(topk_indices, -1, ix)
            xgen = torch.cat((xgen, xcol), dim=1)

    for i in range(num_return_sequences):
        decoded = enc.decode(xgen[i, :max_length].tolist())
        print(f"> {decoded}")


if __name__ == "__main__":
    main()