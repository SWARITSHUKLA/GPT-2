"""
Downloads and tokenizes a Chinchilla-optimal ~2.5B-token subset of FineWeb-Edu
(HuggingFaceFW/fineweb-edu, sample-10BT) into GPT-2 uint16 .npy shards.

Usage:
    python prepare_fineweb.py
"""

import argparse
import multiprocessing as mp
import os

# Disable hf-xet so huggingface_hub uses standard resumable HTTP downloads
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import shutil
import numpy as np
import pyarrow.parquet as pq
import tiktoken
from huggingface_hub import hf_hub_download
from tqdm import tqdm

_enc = None
_eot = None


def init_worker():
    global _enc, _eot
    _enc = tiktoken.get_encoding("gpt2")
    _eot = _enc._special_tokens["<|endoftext|>"]


def tokenize_doc(text: str) -> np.ndarray:
    """Tokenizes a single document with leading <|endoftext|> token into uint16."""
    tokens = [_eot]
    tokens.extend(_enc.encode_ordinary(text))
    tokens_np = np.array(tokens)
    assert (0 <= tokens_np).all() and (tokens_np < 2**16).all(), "token dictionary too large for uint16"
    return tokens_np.astype(np.uint16)


def write_datafile(filename: str, tokens_np: np.ndarray) -> None:
    np.save(filename, tokens_np)


def iter_parquet_texts(parquet_path: str, batch_size: int = 1024):
    pf = pq.ParquetFile(parquet_path)
    for batch in pf.iter_batches(batch_size=batch_size, columns=["text"]):
        for text in batch.column("text").to_pylist():
            if text:
                yield text


def main():
    parser = argparse.ArgumentParser(description="Prepare FineWeb-Edu 2.5B GPT-2 token shards")
    parser.add_argument("--out-dir", type=str, default="edu_fineweb2.5B", help="Output shard directory")
    parser.add_argument("--tmp-dir", type=str, default=".tmp_fineweb_parquet", help="Temporary Parquet download dir")
    parser.add_argument("--shard-size", type=int, default=int(1e8), help="Tokens per shard (default: 100M)")
    parser.add_argument("--val-shards", type=int, default=1, help="Number of validation shards (default: 1 = 100M tokens)")
    parser.add_argument("--train-shards", type=int, default=25, help="Number of training shards (default: 25 = 2.5B tokens)")
    parser.add_argument("--keep-parquet", action="store_true", help="Keep downloaded Parquet files instead of deleting after processing")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, args.out_dir)
    tmp_dir = os.path.join(base_dir, args.tmp_dir)
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(tmp_dir, exist_ok=True)

    total_shards = args.val_shards + args.train_shards
    shard_size = args.shard_size
    nprocs = max(1, (os.cpu_count() or 2) - 2)

    print(f"Target: {args.val_shards} val shard(s) + {args.train_shards} train shard(s) "
          f"({args.train_shards * shard_size:,} train tokens) in {data_dir}")
    print(f"Using {nprocs} worker processes")

    shard_index = 0
    all_tokens_np = np.empty((shard_size,), dtype=np.uint16)
    token_count = 0
    progress_bar = None

    with mp.Pool(nprocs, initializer=init_worker) as pool:
        for file_idx in range(14):
            if shard_index >= total_shards:
                break

            rel_path = f"sample/10BT/{file_idx:03d}_00000.parquet"
            print(f"\nDownloading {rel_path} ...")
            parquet_path = hf_hub_download(
                repo_id="HuggingFaceFW/fineweb-edu",
                repo_type="dataset",
                filename=rel_path,
                local_dir=tmp_dir,
            )
            print(f"Tokenizing {rel_path} ...")

            for tokens in pool.imap(tokenize_doc, iter_parquet_texts(parquet_path), chunksize=64):
                if shard_index >= total_shards:
                    break

                pos = 0
                while pos < len(tokens) and shard_index < total_shards:
                    space = shard_size - token_count
                    take = min(space, len(tokens) - pos)
                    all_tokens_np[token_count : token_count + take] = tokens[pos : pos + take]
                    if progress_bar is None:
                        split = "val" if shard_index < args.val_shards else "train"
                        progress_bar = tqdm(total=shard_size, unit="tokens", desc=f"{split} shard {shard_index:06d}")
                    progress_bar.update(take)
                    token_count += take
                    pos += take

                    if token_count == shard_size:
                        split = "val" if shard_index < args.val_shards else "train"
                        filename = os.path.join(data_dir, f"edufineweb_{split}_{shard_index:06d}.npy")
                        progress_bar.close()
                        progress_bar = None
                        write_datafile(filename, all_tokens_np)
                        print(f"Saved {filename} ({shard_size:,} tokens)", flush=True)
                        shard_index += 1
                        token_count = 0

            if not args.keep_parquet and os.path.exists(parquet_path):
                os.remove(parquet_path)
                print(f"Removed temporary file {rel_path}", flush=True)

    if progress_bar is not None:
        progress_bar.close()

    if not args.keep_parquet and os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"\nDone! Created {shard_index} shards ({shard_index * shard_size:,} total tokens) in {data_dir}")


if __name__ == "__main__":
    main()
