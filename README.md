# HiDream-O1-Image LoRA Trainer

One of the first public LoRA training pipelines for [HiDream-O1-Image](https://huggingface.co/HiDream-ai/HiDream-O1-Image), the #8 open-weight model on the Artificial Analysis T2I Arena.

## Scripts

- **train_lora.py** — LoRA trainer (reverse-engineered from inference code, PEFT + flow-matching x0-MSE)
- **caption_dataset.py** — Dataset captioner using a local multimodal VLM (Gemma-4 E4B)
- **infer_lora.py** — Inference with LoRA on/off comparison

## Quick start

```bash
uv pip install peft
python train_lora.py --data_dir /path/to/images --out_dir outputs/run --resolution 1024 --steps 2500 --rank 16
```

Full technical writeup: [Dev.to](https://dev.to/shinji_shimizu_bb51276a5e/one-of-the-first-public-hidream-o1-image-loras-and-how-to-train-your-own-5hd1) | [Zenn (JP)](https://zenn.dev/...)

The trained LoRA is available on [kotonia.ai/studio](https://kotonia.ai/studio).

