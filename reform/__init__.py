"""REFORM: Reducing Format-Triggered Over-Refusal in Multimodal Jailbreak Defense with Same-Format Benign Images."""
import os

# avoid a pyarrow/vLLM crash and tokenizer thread warnings
os.environ.setdefault("JE_ARROW_MALLOC_CONF", "background_thread:false")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
