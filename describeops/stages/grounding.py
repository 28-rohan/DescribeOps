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
    if not hint and any(len(p.get("centers", [])) >= 3 for p in people):
        hint = "Compare hand movements and body positions from first to last. "
    if not hint:
        context = "Ignore the first (earlier) image except for context. " if previous else ""
    return (context + hint + "Describe the main visible action and objects in one short sentence. "
            "Use present tense. No guesses, names or feelings.")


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
    if _SPECULATION.search(line) or re.search(r"\b(?:the|an?|of|and|to|on|with|in)\.$", line, re.I):
        scene.update(review_only=True, review_reason="speculation or incomplete caption")
    # Pose detections don't establish which of several people a caption means.
    roles = _PERSON.findall(line)
    if (len(proof.get("people", [])) == len(roles) == 1 and not scene.get("entities")
            and not _GROUP.search(line) and not scene.get("review_only")):
        scene["entities"] = [{"desc": roles[0].lower(), "attributes": []}]
