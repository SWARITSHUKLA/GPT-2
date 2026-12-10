import os
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("MODEL_ID", "SWARITSHUKLA/gpt2-124m-fineweb-edu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device).eval()


def generate_text(prompt: str, max_new_tokens: int, temperature: float, top_k: int, seed: int):
    if not prompt.strip():
        return "Please enter a starting prompt."

    torch.manual_seed(int(seed))
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    gen_kwargs = {
        "max_new_tokens": int(max_new_tokens),
        "pad_token_id": tokenizer.eos_token_id,
    }
    if temperature > 0:
        gen_kwargs.update(
            do_sample=True,
            temperature=float(temperature),
            top_k=int(top_k),
        )
    else:
        gen_kwargs.update(do_sample=False)

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)
    return tokenizer.decode(
        outputs[0],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


with gr.Blocks(title="GPT-2 (124M) FineWeb-Edu 2.5B") as demo:
    gr.Markdown(
        f"""# GPT-2 (124M) — Trained from Scratch on FineWeb-Edu (2.5B Tokens)
Pre-trained from scratch in PyTorch on an **NVIDIA H200 NVL Hopper GPU** (`val_loss = 3.2881`).
Model weights: [`{MODEL_ID}`](https://huggingface.co/{MODEL_ID}) · Source: [GitHub](https://github.com/SWARITSHUKLA/GPT-2)"""
    )
    with gr.Row():
        with gr.Column():
            prompt_in = gr.Textbox(label="Prompt", value="the sky is", lines=3)
            max_tokens_in = gr.Slider(10, 200, value=60, step=5, label="Max New Tokens")
            temp_in = gr.Slider(0.0, 1.5, value=1.0, step=0.05, label="Temperature (0 = greedy)")
            topk_in = gr.Slider(1, 100, value=50, step=1, label="Top-K")
            seed_in = gr.Number(value=42, precision=0, label="Seed")
            run_btn = gr.Button("Generate", variant="primary")
        with gr.Column():
            output_box = gr.Textbox(label="Completion", lines=12)

    gr.Examples(
        examples=[
            ["the sky is", 60, 1.0, 50, 42],
            ["Hello, I am an elephant", 60, 1.0, 50, 42],
            ["In physics, quantum mechanics", 80, 0.9, 50, 7],
            ["The history of artificial intelligence", 80, 0.9, 50, 12],
        ],
        inputs=[prompt_in, max_tokens_in, temp_in, topk_in, seed_in],
    )

    run_btn.click(
        fn=generate_text,
        inputs=[prompt_in, max_tokens_in, temp_in, topk_in, seed_in],
        outputs=output_box,
    )

if __name__ == "__main__":
    demo.launch()
