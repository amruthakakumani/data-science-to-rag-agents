"""Download PubMedQA once and load it as a list of simple dictionaries."""

import json
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json"
PATH = Path(__file__).parent / "data" / "pubmedqa.json"


def load():
    if not PATH.exists():
        PATH.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            PATH.write_bytes(response.read())
    records = json.loads(PATH.read_text(encoding="utf-8"))
    return [
        {
            "id": pmid,
            "question": r["QUESTION"],
            "abstract": " ".join(r["CONTEXTS"]),
            "answer": r["final_decision"],
        }
        for pmid, r in records.items()
    ]
