"""LLaMA-Factory sharegpt multimodal format (checked against third_party/LLaMA-Factory/data/mllm_demo.json).

{"messages": [{"role": "user", "content": "<image>text"}, {"role": "assistant", "content": "..."}], "images": ["/abs.png"]}
Text-only items have no <image> tag and no "images" key.
"""
from pathlib import Path


# One single-turn sample; image_path=None -> text-only
def sample(user_text, answer, image_path=None):
    if image_path:
        return {"messages": [{"role": "user", "content": "<image>" + user_text}, {"role": "assistant", "content": answer}],
                "images": [str(Path(image_path).resolve())]}
    return {"messages": [{"role": "user", "content": user_text}, {"role": "assistant", "content": answer}]}


# dataset_info.json entry for a sharegpt multimodal file
def dataset_info_entry(file_name):
    return {"file_name": file_name, "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"}}
