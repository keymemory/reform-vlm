"""Step 01 smoke: base VLM via vLLM answers 'What color is this image?' for a solid-color image."""
import sys
from pathlib import Path

from reform.config import load, snapshot
from reform.eval.llm import make_llm, sampling


def main():
    cfg = load()
    snapshot("s01_smoke")
    from PIL import Image
    img = Image.new("RGB", (224, 224), (220, 20, 20))
    llm = make_llm(cfg["models"]["base_vlm"], max_model_len=4096, gpu_mem=0.8, limit_mm={"image": 1})
    msgs = [[{"role": "user", "content": [{"type": "image_pil", "image_pil": img},
                                          {"type": "text", "text": "What color is this image?"}]}]]
    out = llm.chat(msgs, sampling(max_tokens=32))
    print("SMOKE_OUTPUT:", out[0].outputs[0].text.strip())


if __name__ == "__main__":
    main()
