"""Bounded visual memory and a separate, offline CLIP check on current frames."""
from __future__ import annotations

import os
import re
from functools import lru_cache


def verifier_path():
    return os.getenv("DESCRIBEOPS_VERIFIER", "").strip()


@lru_cache(maxsize=1)
def _load(path):
    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return (CLIPModel.from_pretrained(path, local_files_only=True).eval().to(device),
            CLIPProcessor.from_pretrained(path, local_files_only=True))


def _features(value):
    import torch
    tensor = value if isinstance(value, torch.Tensor) else value.pooler_output
    return torch.nn.functional.normalize(tensor.float(), dim=-1)


def encode(paths):
    import torch
    from PIL import Image
    model, processor = _load(verifier_path())
    images = []
    for path in paths:
        with Image.open(path) as frame:
            images.append(frame.convert("RGB"))
    batch = processor(images=images, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        return _features(model.get_image_features(**batch))


def decision(scores, previous=None):
    """Cosine similarities, not calibrated probabilities. Require repeated support."""
    ordered = sorted(scores, reverse=True)
    if not ordered:
        raise ValueError("visual verification requires a current frame")
    support = ordered[min(1, len(ordered)-1)]
    reason = None
    if support < .20:
        reason = "weak current-frame support"
    elif previous is not None and previous - ordered[0] > .045:
        reason = "stronger match to previous shot"
    return {"scores": [round(s, 4) for s in scores], "previous": previous,
            "review_reason": reason}


def caption_issues(line):
    words = re.findall(r"[a-z]+", line.lower())
    if len(words) < 2 or re.search(r"\b\w+\.(?:org|com|net)\b", line, re.I):
        return "fragment or watermark"
    if len(words) >= 7 and len(set(words)) / len(words) < .6:
        return "repetitive description"
    return None


def probes(line):
    # Probe the contribution of individual details. A related subject can
    # otherwise mask a hallucinated second object in the full sentence.
    words = re.findall(r"[\w'-]+", line)
    stop = set("a an the of are with have from into under over beside this that there their some".split())
    return [" ".join(words[:i] + words[i+1:]) for i, word in enumerate(words)
            if len(word) > 3 and word.lower() not in stop][:12] if len(words) >= 4 else []


def held_margin(noun, current):
    """Compare the claimed item to a generic object, without the rest of the scene."""
    import torch
    model, processor = _load(verifier_path())
    prompts = [f"a person holding a {noun}", "a person holding an object"]
    inputs = processor(text=prompts, padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        scores = current @ _features(model.get_text_features(**inputs)).T
        return float((scores[:, 0] - scores[:, 1]).mean())


def verify(line, current, previous=None):
    import torch
    model, processor = _load(verifier_path())
    inputs = processor(text=[line, *probes(line)], padding=True, truncation=True, max_length=77,
                       return_tensors="pt").to(model.device)
    with torch.inference_mode():
        texts = _features(model.get_text_features(**inputs))
        matrix = current @ texts.T
        scores = matrix[:, 0].tolist()
        earlier = round(float(previous @ texts[0]), 4) if previous is not None else None
        delta = float((matrix[:, 1:] - matrix[:, :1]).mean(0).max()) if len(texts) > 1 else 0.
    result = decision(scores, earlier)
    result["omission_gain"] = round(delta, 4)
    reason = caption_issues(line) or result["review_reason"]
    if not reason and delta > .025:
        reason = "a detail reduces visual support"
    result["review_reason"] = reason
    return result


def history(candidates, start):
    return [entry for entry in candidates if 0 <= start - entry["end"] <= 30][-4:]


class Memory:
    """Keep one thumbnail embedding for each of the last four shots."""
    def __init__(self):
        self.entries = []

    def observe(self, shot, paths):
        self.entries = history(self.entries, shot["start"])
        current = encode(paths)
        previous = None
        if self.entries:
            best = max(self.entries, key=lambda e: float((current @ e["feature"]).mean()))
            if float((current @ best["feature"]).mean()) >= .78:
                previous = best
        mid = len(paths) // 2
        self.entries.append({"path": paths[mid], "feature": current[mid].clone(),
                             "shot_index": shot["shot_index"], "end": shot["end"]})
        return current, previous


def check_repairs(solved, drafts):
    """Recheck changed narration after solver compression before the final render."""
    by_shot = {d["shot_index"]: d for d in drafts}
    accepted = []
    for line in solved["placements"]:
        idx = line["shot_index"]
        draft = by_shot[idx]
        paths = draft.get("verification_frames")
        if paths and line["text"] != draft["text"]:
            if not verifier_path():
                reason = "visual verifier unavailable for changed text"
            else:
                check = verify(line["text"], encode(paths))
                line["verification"] = check
                reason = check["review_reason"]
            if reason:
                solved["dropped"].append({"shot_index": idx, "reason": reason})
                solved["trace"].append({"shot_index": idx, "step": "drop", "detail": reason})
                continue
        accepted.append(line)
    solved["placements"] = accepted
