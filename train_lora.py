"""Minimal LoRA trainer for HiDream-O1-Image (Pixel-level Unified Transformer).

Reverse-engineered from inference.py / models/pipeline.py:
  - The model is a flow-matching image generator whose head (`final_layer2`)
    predicts the *clean* image x0 (patch layout, values in [-1, 1]).
  - Inference builds v = (x_pred - z) / sigma and feeds -v to a FlowMatch
    scheduler, which is exactly the rectified-flow velocity (noise - x0) when
        z_t = (1 - sigma) * x0 + sigma * (NOISE_SCALE * eps).
  - Therefore the training objective is simply MSE(x_pred, x0) on the image
    tokens, with the model's timestep input = (1 - sigma).

LoRA is attached (via PEFT) to the language-model decoder linears only; the
vision encoder and the x/t embedders + final head are frozen.

This is the smoke-test / validation trainer: point it at a small, coherent
style set (~30-50 images) and deliberately overfit to prove the loop bites.

  uv pip install peft
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python train_lora.py \
      --data_dir /path/to/style_imgs --out_dir outputs/lora_smoke \
      --resolution 1024 --steps 800 --rank 16
"""
import argparse
import glob
import math
import os
import random

import einops
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor

from models.qwen3_vl_transformers import Qwen3VLForConditionalGeneration
from models.pipeline import (
    NOISE_SCALE,
    PATCH_SIZE,
    T_EPS,
    TENSOR_TRANSFORM,
    build_t2i_text_sample,
    generate_image,
)
from inference import add_special_tokens, get_tokenizer

IMG_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp")
PROJ_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj",
                 "gate_proj", "up_proj", "down_proj")


def patch_align(w, h, res):
    """Scale (w, h) to ~res^2 area, each side rounded to a multiple of PATCH_SIZE."""
    scale = math.sqrt((res * res) / (w * h))
    nw = max(PATCH_SIZE, round(w * scale / PATCH_SIZE) * PATCH_SIZE)
    nh = max(PATCH_SIZE, round(h * scale / PATCH_SIZE) * PATCH_SIZE)
    return int(nw), int(nh)


def load_x0(path, res, device, dtype):
    """Load an image -> clean patch tensor x0 of shape [1, N, 3*PATCH_SIZE^2] in [-1,1]."""
    pil = Image.open(path).convert("RGB")
    nw, nh = patch_align(pil.width, pil.height, res)
    pil = pil.resize((nw, nh), Image.LANCZOS)
    img = TENSOR_TRANSFORM(pil)  # [3, nh, nw] in [-1, 1]
    x0 = einops.rearrange(
        img, "c (h p1) (w p2) -> (h w) (c p1 p2)", p1=PATCH_SIZE, p2=PATCH_SIZE
    ).unsqueeze(0)
    return x0.to(device, dtype), nw, nh


def caption_for(path, default):
    txt = os.path.splitext(path)[0] + ".txt"
    if os.path.exists(txt):
        with open(txt, encoding="utf-8") as f:
            s = f.read().strip()
        if s:
            return s
    return default


def main():
    p = argparse.ArgumentParser("HiDream-O1-Image LoRA trainer (smoke test)")
    p.add_argument("--model_path", default="models_weights/HiDream-O1-Image")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--default_caption", default="anime illustration, high quality")
    p.add_argument("--resolution", type=int, default=1024,
                   help="Target area per training image (1024 -> ~1024 patch tokens).")
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--save_every", type=int, default=400)
    p.add_argument("--sample_every", type=int, default=0,
                   help="If >0, render an on/off comparison every N steps (slow).")
    p.add_argument("--sample_prompt", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--flash", action="store_true",
                   help="Use flash-attn in the training forward (default: 4D mask path).")
    p.add_argument("--no_sample", action="store_true",
                   help="Skip the final on/off render (use for fast integration smoke).")
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- data ----
    files = sorted(
        f for ext in IMG_EXTS for f in glob.glob(os.path.join(args.data_dir, ext))
    )
    assert files, f"no images found in {args.data_dir}"
    data = [(f, caption_for(f, args.default_caption)) for f in files]
    print(f"[data] {len(data)} images from {args.data_dir}")

    # ---- model ----
    print(f"[load] {args.model_path}")
    processor = AutoProcessor.from_pretrained(args.model_path)
    tokenizer = get_tokenizer(processor)
    add_special_tokens(tokenizer)
    # low_cpu_mem_usage streams shards into the model without a second host-RAM
    # copy (host has only 60 GB; the full .to()-after-load spike likely OOM-killed
    # the earlier run mid-load). dtype= replaces the deprecated torch_dtype=.
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    gen = model.model  # Qwen3VLModel; linears get LoRA-swapped in place below
    cfg = gen.config

    from peft import LoraConfig, get_peft_model

    targets = [
        n for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear)
        and n.endswith(PROJ_SUFFIXES)
        and "language_model" in n
        and "visual" not in n
    ]
    print(f"[lora] attaching to {len(targets)} linears (rank={args.rank})")
    model = get_peft_model(
        model,
        LoraConfig(r=args.rank, lora_alpha=args.alpha, target_modules=targets,
                   lora_dropout=0.0, bias="none"),
    )
    # keep adapter params in fp32 for stable optimization; base stays bf16
    trainable = []
    for _, prm in model.named_parameters():
        if prm.requires_grad:
            prm.data = prm.data.float()
            trainable.append(prm)
    print(f"[lora] trainable params: {sum(p.numel() for p in trainable)/1e6:.2f}M")

    opt = torch.optim.AdamW(trainable, lr=args.lr)

    def render(prompt, tag, step):
        h = w = args.resolution
        gen.eval()
        with torch.no_grad():
            img_on = generate_image(model=gen, processor=processor, prompt=prompt,
                                    height=h, width=w, num_inference_steps=20,
                                    guidance_scale=5.0, shift=3.0, seed=42)
            img_on.save(os.path.join(args.out_dir, f"sample_{step:05d}_on.png"))
            with model.disable_adapter():
                img_off = generate_image(model=gen, processor=processor, prompt=prompt,
                                         height=h, width=w, num_inference_steps=20,
                                         guidance_scale=5.0, shift=3.0, seed=42)
                img_off.save(os.path.join(args.out_dir, f"sample_{step:05d}_off.png"))
        gen.train()
        print(f"[sample] step {step} -> on/off saved ({tag})")

    # ---- train ----
    gen.train()
    running = 0.0
    for step in range(1, args.steps + 1):
        path, caption = random.choice(data)
        x0, nw, nh = load_x0(path, args.resolution, device, dtype)

        s = build_t2i_text_sample(caption, nh, nw, tokenizer, processor, cfg)
        s = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in s.items()}

        sigma = random.uniform(T_EPS, 1.0)
        eps = torch.randn_like(x0)
        z_t = (1.0 - sigma) * x0 + sigma * (NOISE_SCALE * eps)
        t = torch.tensor([1.0 - sigma], device=device, dtype=torch.float32)

        with torch.autocast(device.type, dtype=dtype):
            out = gen(input_ids=s["input_ids"], position_ids=s["position_ids"],
                      vinputs=z_t, timestep=t, token_types=s["token_types"],
                      use_flash_attn=args.flash)
            x_pred = out.x_pred[0, s["vinput_mask"][0]]  # [N, patch_dim]
        loss = F.mse_loss(x_pred.float(), x0[0].float())

        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

        running += loss.item()
        if step % 20 == 0:
            print(f"[step {step:5d}/{args.steps}] loss={running/20:.4f} "
                  f"(last {nw}x{nh}, sigma={sigma:.3f})")
            running = 0.0

        if args.sample_every and step % args.sample_every == 0:
            render(args.sample_prompt or data[0][1], "periodic", step)
        if step % args.save_every == 0:
            model.save_pretrained(args.out_dir)

    model.save_pretrained(args.out_dir)
    print(f"[done] adapter saved -> {args.out_dir}")
    if not args.no_sample:
        render(args.sample_prompt or data[0][1], "final", args.steps)


if __name__ == "__main__":
    main()
