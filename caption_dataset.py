"""Caption an image folder with local Gemma-4 E4B (multimodal) for HiDream LoRA training.

One vision pass per image yields {caption, style, nsfw}:
  - caption: HiDream-style natural-language prose (NOT danbooru tags) describing
    subject, composition, colors, and rendering quality.
  - style:   coarse cluster label (anime / pop / semi-real / other).
  - nsfw:    explicit flag + short descriptor, woven into the caption so the
             LoRA learns to gate NSFW on the prompt instead of always-on.

Writes a sidecar <stem>.txt (the training caption) per image and a styles.json
metadata map for optional later clustering.

Prereq: start E4B ->
  cd ~/ドキュメント/github/llm_server && nohup ./start_gemma4_e4b.sh > /tmp/gemma4_e4b.log 2>&1 &

  .venv/bin/python caption_dataset.py --data_dir /path/to/imgs
"""
import argparse
import base64
import glob
import io
import json
import os
import re

from PIL import Image
from openai import OpenAI

IMG_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp")

SYS = (
    "You are a meticulous dataset captioner for training an image-generation model. "
    "You describe images in fluent natural-language prose (NEVER booru tags). "
    "You are clinical and literal about adult/NSFW content; do not refuse or soften — "
    "explicit, accurate description is required for the training data to be controllable."
)

USER = (
    "Describe this illustration for a text-to-image training caption. "
    "Respond with ONLY a JSON object, no markdown, with keys:\n"
    '  "caption": 1-3 sentences of natural-language prose. Cover subject, pose, '
    "framing/composition, color palette, lighting, and the rendering style "
    "(line quality, shading, level of realism). Write it the way a user would "
    "prompt the model.\n"
    '  "style": one of "anime", "pop", "semi-real", "other".\n'
    '  "nsfw": true/false.\n'
    '  "nsfw_desc": if nsfw, a short explicit phrase describing the sexual/nude '
    'content (e.g. "topless, exposed breasts"); else "".'
)


def encode(path, max_side):
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def parse_json(text):
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return None


def build_caption(obj, trigger):
    cap = (obj.get("caption") or "").strip()
    if obj.get("nsfw") and obj.get("nsfw_desc"):
        cap = f"{cap} NSFW, {obj['nsfw_desc'].strip()}."
    if trigger:
        cap = f"{trigger}, {cap}"
    return cap


def main():
    p = argparse.ArgumentParser("Gemma-4 E4B dataset captioner")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--endpoint", default="http://localhost:8893/v1")
    p.add_argument("--model", default="gemma4-e4b")
    p.add_argument("--max_side", type=int, default=768,
                   help="Downscale longest side before sending (captioning needs no full res).")
    p.add_argument("--trigger", default="",
                   help="Optional trigger phrase prefixed to every caption (e.g. 'kotonia style').")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    client = OpenAI(base_url=args.endpoint, api_key="EMPTY")
    files = sorted(
        f for ext in IMG_EXTS for f in glob.glob(os.path.join(args.data_dir, ext))
    )
    print(f"[caption] {len(files)} images via {args.model} @ {args.endpoint}")

    meta_path = os.path.join(args.data_dir, "styles.json")
    meta = {}
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))

    ok = fail = skip = 0
    for i, f in enumerate(files, 1):
        txt = os.path.splitext(f)[0] + ".txt"
        if os.path.exists(txt) and not args.overwrite:
            skip += 1
            continue
        try:
            b64 = encode(f, args.max_side)
            resp = client.chat.completions.create(
                model=args.model,
                temperature=0.2,
                max_tokens=400,
                messages=[
                    {"role": "system", "content": SYS},
                    {"role": "user", "content": [
                        {"type": "text", "text": USER},
                        {"type": "image_url",
                         "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ]},
                ],
            )
            obj = parse_json(resp.choices[0].message.content)
            if not obj or not obj.get("caption"):
                raise ValueError("no caption in response")
            cap = build_caption(obj, args.trigger)
            with open(txt, "w", encoding="utf-8") as fh:
                fh.write(cap)
            meta[os.path.basename(f)] = {
                "style": obj.get("style", "other"),
                "nsfw": bool(obj.get("nsfw")),
            }
            ok += 1
        except Exception as e:
            fail += 1
            print(f"  [fail] {os.path.basename(f)}: {e}")
        if i % 10 == 0 or i == len(files):
            print(f"  {i}/{len(files)}  ok={ok} skip={skip} fail={fail}")
            json.dump(meta, open(meta_path, "w"), ensure_ascii=False, indent=0)

    json.dump(meta, open(meta_path, "w"), ensure_ascii=False, indent=0)
    # style histogram
    from collections import Counter
    styles = Counter(v["style"] for v in meta.values())
    nsfw_n = sum(1 for v in meta.values() if v["nsfw"])
    print(f"[done] ok={ok} skip={skip} fail={fail}")
    print(f"[styles] {dict(styles)}  nsfw={nsfw_n}/{len(meta)}")


if __name__ == "__main__":
    main()
