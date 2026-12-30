"""Temporal caption instructions and conservative links from prose to pose tracks."""
import re


def task(previous, proof):
    people = proof.get("people", [])
    context = "Ignore the first image except for context. " if previous else ""
    hint = ""
    if any(p.get("inverted") for p in people):
        hint = "Check how the body turns. "
    elif any(p.get("arm_change") for p in people):
        hint = "Compare the hands at the start and end. Describe any clear change in arm position. "
    elif any(p.get("arms_up") for p in people):
        hint = "Check how the arms move. "
    elif any(len(p.get("centers", [])) >= 3 and
             max(y for _, x, y in p["centers"]) - min(y for _, x, y in p["centers"]) > .18
             for p in people):
        hint = "Check changes in body height against the background. "
    if not hint:
        context = "Ignore the first (earlier) image except for context. " if previous else ""
    return (context + hint + "Describe only the main visible action in at most 14 words. "
            "Use present tense. No guesses, names, feelings or camera commentary.")


_PERSON = re.compile(r"\b(man|woman|person|boy|girl)\b", re.I)
_GROUP = re.compile(r"\b(men|women|people|boys|girls|children|crowd|group|couple|pair|another|others)\b", re.I)
_SPECULATION = re.compile(
    r"\b(possibly|perhaps|probably|presumably|likely|apparently|seem(?:s|ing)? to|"
    r"appear(?:s|ing)? to|as if|celebration|farewell|protest|in order to)\b", re.I)
_INTENT = re.compile(
    r" (?:in (?:a |an )?(?:collective |unified )?(?:gesture|sign|act) of|"
    r"as if|presumably|possibly|probably|perhaps) .*$", re.I)


def ground(scene, proof):
    line = scene["description"]
    concise = re.sub(r"^(?:in the sequence, |the (?:image|scene) shows )", "", line, flags=re.I)
    concise = re.sub(r",? (?:with (?:a |an )?(?:thoughtful|serious|determined|concerned|tense)"
                     r" expression|in (?:a |an )?(?:close, )?intimate moment)\.$", ".", concise, flags=re.I)
    if concise and concise != line:
        scene["original_caption"] = line
        line = concise[0].upper() + concise[1:]
        scene.update(description=line, actions=[line])
    # A number attached to a vehicle or uniform needs matching repeated OCR.
    match = re.search(r",? (?:numbered|marked with the number|bearing the number) (\d+),?", line, re.I)
    if match and not any(match[1] in re.findall(r"\d+", w) for w in proof.get("text", [])):
        scene["original_caption"] = line
        line = line[:match.start()] + line[match.end():]
        scene.update(description=line, actions=[line])
    clean = _INTENT.split(line)[0].rstrip(" ,.")
    if clean and clean != line.rstrip(".") and len(clean.split()) >= 4:
        scene.setdefault("original_caption", line)
        line = clean + "."
        scene.update(description=line, actions=[line])
    if _SPECULATION.search(line) or re.search(r"\b(?:the|an?|of|and|to|on|with|in|as|while|he|she|they|his|her|their|then|or|from|at|by|is|are)\.$", line, re.I):
        scene.update(review_only=True, review_reason="speculation or incomplete caption")
    # Pose detections don't establish which of several people a caption means.
    roles = _PERSON.findall(line)
    if (len(proof.get("people", [])) == len(roles) == 1 and not scene.get("entities")
            and not _GROUP.search(line) and not scene.get("review_only")):
        scene["entities"] = [{"desc": roles[0].lower(), "attributes": []}]


_HELD = re.compile(
    r"\b(?:hold(?:s|ing)?|carr(?:y|ies|ying)) (?:an? |the )?"
    r"((?:[a-z-]+ ){0,3}[a-z-]+?)(?=,|\.|$| (?:while|with|in|on|at|and|to|near|as|by|from)\b)",
    re.I,
)


def held_object(line):
    match = _HELD.search(line)
    if match:
        noun = match[1].lower().split()[-1]
        if noun not in {"object", "something", "it", "other", "him", "her", "them", "hands"}:
            return noun
    return None


def confirms(noun, answer):
    words = re.findall(r"[a-z]+", answer.lower())
    if set(words) & {"no", "none", "nothing", "not", "unclear", "unknown", "possibly"}:
        return False
    return noun in words
