"""Generate one alternative in a short-lived process so GPU memory is released."""

import json
import sys
from pathlib import Path

from describeops._compat import stub_broken_torchcodec
from describeops.llm import client


def main() -> None:
    stub_broken_torchcodec()
    request = json.load(sys.stdin)
    folder = Path(request["folder"])
    prompt = (
        "Rewrite this audio description in different words. Use one short objective "
        "present-tense sentence, preserve the main visual action, add no new facts. "
        "Return only the sentence without quotes.\n" + request["text"]
    )
    result = client.complete(
        stage="review_rewrite",
        model=client.DEFAULT_LOCAL_VLM_MODEL,
        backend="local",
        messages=[{"role": "user", "content": prompt}],
        db_path=folder / "llm_costs.sqlite3",
        max_tokens=100,
    )
    print(json.dumps(result.strip().strip('"')))


if __name__ == "__main__":
    main()
