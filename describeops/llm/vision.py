"""Local, offline caption-only alternatives. Other pipeline text calls keep their own model."""
import json
import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def load(directory: str):
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    config = AutoConfig.from_pretrained(directory, local_files_only=True)
    if config.model_type not in {"idefics3", "smolvlm", "qwen3_vl"}:
        raise ValueError("Use a local SmolVLM or Qwen3-VL checkpoint")
    options = {}
    if config.model_type == "qwen3_vl":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForImageTextToText.from_pretrained(
        directory, local_files_only=True, dtype=torch.float16,
        device_map={"": 0}, attn_implementation="sdpa", **options,
    ).eval()
    processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
    if config.model_type == "qwen3_vl":
        processor.tokenizer.padding_side = 'left'
        processor.image_processor.size = {"shortest_edge": 64 * 32**2, "longest_edge": 112 * 32**2}
    else:
        processor.image_processor.do_image_splitting = False
        processor.image_processor.size = {"longest_edge": 512}
    return model, processor


def shared_model():
    """Limit the combined caption and text path to local Qwen3-VL checkpoints."""
    directory = os.getenv("DESCRIBEOPS_CAPTION_MODEL")
    if not directory or os.getenv("DESCRIBEOPS_PERFORMANCE", "on").lower() in {"0", "off"}:
        return None
    config = Path(directory) / "config.json"
    if config.is_file() and json.loads(config.read_text(encoding="utf8")).get("model_type") == "qwen3_vl":
        return directory
    return None


def batch_size():
    return max(1, min(6, int(os.getenv("DESCRIBEOPS_BATCH_SIZE", "4"))))


def _decode(directory, requests, max_tokens):
    import torch
    from PIL import Image

    model, processor = load(directory)
    questions, images = [], []
    for paths, prompt in requests:
        for path in paths:
            with Image.open(Path(path)) as image:
                images.append(image.convert("RGB"))
        content = [{"type": "image"} for _ in paths] + [{"type": "text", "text": prompt}]
        questions.append(processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False
        ))
    inputs = processor(text=questions, images=images or None, padding=True,
                       return_tensors="pt").to("cuda", torch.float16)
    width = inputs.input_ids.shape[1]
    lengths = inputs.attention_mask.sum(dim=1).tolist()
    with torch.inference_mode():
        tokens = model.generate(**inputs, do_sample=False, max_new_tokens=max_tokens, use_cache=True)
        rows = tokens[:, width:].tolist()
    pad_id = processor.tokenizer.pad_token_id
    return [(processor.decode(row, skip_special_tokens=True).strip(), size,
             len(row) - row.count(pad_id)) for row, size in zip(rows, lengths, strict=True)]


def generate_many(directory, requests, max_tokens=36):
    """Split on OOM after leaving the handler so failed tensors can be freed."""
    import torch

    if not requests:
        return []
    try:
        return _decode(directory, requests, max_tokens)
    except torch.cuda.OutOfMemoryError:
        if len(requests) == 1:
            raise
    torch.cuda.empty_cache()
    mid = len(requests) // 2
    return (generate_many(directory, requests[:mid], max_tokens)
            + generate_many(directory, requests[mid:], max_tokens))


def generate(directory: str, paths: list[str], prompt: str):
    return generate_many(directory, [(paths, prompt)])[0]
