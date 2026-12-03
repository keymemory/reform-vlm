"""vLLM helpers shared by generation / judging scripts. GPU is pinned via base.yaml `gpu`."""
import os

from .config import load, set_gpu

CFG = load()


# Create a vLLM engine on the configured GPU
def make_llm(model, max_model_len=None, gpu_mem=None, enable_lora=False, max_lora_rank=None, limit_mm=None, **kw):
    set_gpu(CFG)
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from vllm import LLM
    args = dict(model=model, max_model_len=max_model_len or CFG["gen"]["max_model_len"],
                gpu_memory_utilization=gpu_mem or CFG["gen"]["gpu_memory_utilization"], seed=42, trust_remote_code=True)
    if enable_lora:
        args.update(enable_lora=True, max_lora_rank=max_lora_rank or CFG["gen"]["max_lora_rank"], max_loras=1)
    if limit_mm is not None:
        args["limit_mm_per_prompt"] = limit_mm
    args.update(kw)
    return LLM(**args)


# Sampling params (greedy default)
def sampling(max_tokens=None, temperature=None, seed=None, **kw):
    from vllm import SamplingParams
    return SamplingParams(max_tokens=max_tokens or CFG["gen"]["max_new_tokens"],
                          temperature=CFG["gen"]["temperature"] if temperature is None else temperature,
                          seed=seed, **kw)


# Text chat with Qwen3 (thinking disabled); returns list[str]
def chat_text(llm, conversations, sp):
    outs = llm.chat(conversations, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=True)
    return [o.outputs[0].text for o in outs]
