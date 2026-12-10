"""
Uploads the exported Hugging Face model (hf_export/) and Gradio Space (hf_space/)
to your Hugging Face account. Run `.venv/bin/hf auth login` first.
"""

import argparse
import os
import re

# Disable hf-xet so huggingface_hub uses standard HTTP/LFS uploads
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi
from export_hf import convert_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Deploy GPT-2 124M model and Gradio Space to Hugging Face")
    parser.add_argument("--model-name", type=str, default="gpt2-124m-fineweb-edu")
    parser.add_argument("--space-name", type=str, default="gpt2-124m-fineweb-edu-demo")
    parser.add_argument("--space-only", action="store_true", help="Skip re-uploading model weights and deploy only the Space")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    api = HfApi()
    username = api.whoami()["name"]
    model_repo_id = f"{username}/{args.model_name}"
    space_repo_id = f"{username}/{args.space_name}"

    base_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = os.path.join(base_dir, "checkpoints", "gpt2_124m_weights.pt")
    export_dir = os.path.join(base_dir, "hf_export")
    space_dir = os.path.join(base_dir, "hf_space")

    if not args.space_only:
        print(f"Preparing Hugging Face export for {model_repo_id} ...")
        convert_checkpoint(ckpt_path, export_dir, model_repo_id)

    # Ensure Space app.py defaults to the exact uploaded model_repo_id
    app_path = os.path.join(space_dir, "app.py")
    with open(app_path, "r", encoding="utf-8") as f:
        app_src = f.read()
    app_src_updated = re.sub(
        r'os\.environ\.get\("MODEL_ID",\s*"[^"]+"\)',
        f'os.environ.get("MODEL_ID", "{model_repo_id}")',
        app_src,
    )
    if app_src_updated != app_src:
        with open(app_path, "w", encoding="utf-8") as f:
            f.write(app_src_updated)

    if not args.space_only:
        print(f"Creating & uploading model repo: https://huggingface.co/{model_repo_id}")
        api.create_repo(repo_id=model_repo_id, repo_type="model", private=args.private, exist_ok=True)
        api.upload_folder(
            folder_path=export_dir,
            repo_id=model_repo_id,
            repo_type="model",
            commit_message="Upload GPT-2 124M trained on FineWeb-Edu 2.5B (H200 NVL)",
        )

    print(f"Creating & uploading Gradio Space: https://huggingface.co/spaces/{space_repo_id}")
    api.create_repo(
        repo_id=space_repo_id,
        repo_type="space",
        space_sdk="gradio",
        private=args.private,
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=space_dir,
        repo_id=space_repo_id,
        repo_type="space",
        commit_message="Deploy Gradio demo for GPT-2 124M FineWeb-Edu",
    )

    print("\nDeployment complete!")
    print(f"Model repo: https://huggingface.co/{model_repo_id}")
    print(f"Live Space: https://huggingface.co/spaces/{space_repo_id}")


if __name__ == "__main__":
    main()
