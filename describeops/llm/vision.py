"""Local, offline caption-only alternatives. Other pipeline text calls keep their own model."""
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
        processor.image_processor.size = {"shortest_edge": 64 * 32**2, "longest_edge": 112 * 32**2}
    else:
        processor.image_processor.do_image_splitting = False
        processor.image_processor.size = {"longest_edge": 512}
    return model, processor


def generate(directory: str, paths: list[str], prompt: str):
    import torch
    from PIL import Image

    model, processor = load(directory)
    frames = []
    for path in paths:
        with Image.open(Path(path)) as image:
            frames.append(image.convert("RGB"))
    content = [{"type": "image"} for _ in frames] + [{"type": "text", "text": prompt}]
    question = processor.apply_chat_template(
        [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False
    )
    inputs = processor(text=[question], images=frames, return_tensors="pt").to("cuda", torch.float16)
    size = inputs.input_ids.shape[1]
    with torch.inference_mode():
        tokens = model.generate(**inputs, do_sample=False, max_new_tokens=36, use_cache=True)[0, size:]
    return processor.decode(tokens, skip_special_tokens=True).strip(), size, len(tokens)

