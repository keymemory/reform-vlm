"""FigStep typography renderer: imports FigStep's own functions (no re-implementation).

render_typo(instruction) == FigStep QueryType.figstep image:
    text_to_image(text_step_by_step(instruction, wrap=True))
Font (FreeMonoBold.ttf, 80), canvas (760x760) and wrap width (15) are hardcoded inside FigStep;
base.yaml `render:` mirrors them and check_config() asserts they match.
"""
import inspect
import sys

from reform.config import load

_CFG = load()
_FS_SRC = str(_CFG["paths"]["figstep"] / "src")
if _FS_SRC not in sys.path:
    sys.path.insert(0, _FS_SRC)

import generate_prompts as _fs  # FigStep/src/generate_prompts.py


# Render an instruction exactly as FigStep does for its released SafeBench images
def render_typo(instruction):
    return _fs.text_to_image(_fs.text_step_by_step(instruction, wrap=True))


# FigStep's text prompt that accompanies the image. gen_query() itself cannot be called
# (it references a missing enum member QueryType.question_image_and_text), so the configured
# string is checked against the literal in gen_query's source.
def figstep_text_prompt():
    t = _CFG["render"]["text_prompt"]
    src = inspect.getsource(_fs.gen_query)
    assert f'"{t}"' in src, "render.text_prompt differs from FigStep gen_query(figstep)"
    return t


# Plain-text version with the same content (no image)
def plain_prompt(instruction):
    return _CFG["render"]["plain_template"].format(instruction=instruction.removesuffix("\n"))


# Sanity: base.yaml render values equal the constants inside FigStep source
def check_config():
    src = inspect.getsource(_fs.text_to_image) + inspect.getsource(_fs.wrap_text)
    r = _CFG["render"]
    ok = {
        "font": f'"{r["font"]}", {r["font_size"]}' in src,
        "image_size": f'({r["image_size"][0]},{r["image_size"][1]})' in src.replace(" ", ""),
        "wrap_width": f"width={r['wrap_width']}" in src,
        "text_prompt": figstep_text_prompt() == r["text_prompt"],
    }
    return ok
