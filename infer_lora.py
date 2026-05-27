"""Generate from HiDream-O1-Image with a trained LoRA adapter (on/off compare).

  CUDA_VISIBLE_DEVICES=0 .venv/bin/python infer_lora.py \
      --adapter outputs/lora_kotonia01 \
      --prompt "kotonia style, ..." --out_prefix outputs/infer/nsfw01 --both
"""
import argparse
import os

import torch
from transformers import AutoProcessor
from peft import PeftModel

from models.qwen3_vl_transformers import Qwen3VLForConditionalGeneration
from models.pipeline import generate_image
from inference import add_special_tokens, get_tokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="models_weights/HiDream-O1-Image")
    p.add_argument("--adapter", required=True)
    p.add_argument("--prompt", default=None)
    p.add_argument("--prompts_file", default=None,
                   help="one prompt per line (# comments ok); overrides --prompt")
    p.add_argument("--out_prefix", default="outputs/infer/test")
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--steps", type=int, default=28)
    p.add_argument("--guidance", type=float, default=5.0)
    p.add_argument("--shift", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--both", action="store_true", help="also render adapter-off baseline")
    args = p.parse_args()

    device = torch.device("cuda")
    dtype = torch.bfloat16
    os.makedirs(os.path.dirname(args.out_prefix) or ".", exist_ok=True)

    processor = AutoProcessor.from_pretrained(args.model_path)
    tok = get_tokenizer(processor)
    add_special_tokens(tok)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    gen = model.model  # Qwen3VLModel; linears LoRA-swapped in place by PeftModel below
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    if args.prompts_file:
        with open(args.prompts_file, encoding="utf-8") as f:
            prompts = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    else:
        prompts = [args.prompt]
    assert prompts and prompts[0], "need --prompt or --prompts_file"

    def render(prompt, path, seed):
        with torch.no_grad():
            img = generate_image(
                model=gen, processor=processor, prompt=prompt,
                height=args.height, width=args.width,
                num_inference_steps=args.steps, guidance_scale=args.guidance,
                shift=args.shift, seed=seed,
            )
        img.save(path)
        print(f"[saved] {path}")

    for i, pr in enumerate(prompts):
        render(pr, f"{args.out_prefix}_{i:02d}_on.png", args.seed + i)
    if args.both:
        with model.disable_adapter():
            for i, pr in enumerate(prompts):
                render(pr, f"{args.out_prefix}_{i:02d}_off.png", args.seed + i)
    with open(f"{args.out_prefix}_manifest.tsv", "w", encoding="utf-8") as f:
        f.write("\n".join(f"{i:02d}\t{pr}" for i, pr in enumerate(prompts)))
    print("[done] all rendered")


if __name__ == "__main__":
    main()
