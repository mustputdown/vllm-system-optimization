#!/usr/bin/env python3
"""Build a fixed, token-length-filtered ShareGPT benchmark subset."""
import hashlib
import json
import random
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/ShareGPT_V3_unfiltered_cleaned_split.json"
MODEL = ROOT / ".cache/models/Qwen2.5-7B-Instruct"
OUT = ROOT / "data/prepared/sharegpt"
SEED = 20261209
COUNT = 512


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    raw = json.loads(RAW.read_text())
    valid = []
    for item in raw:
        turns = item.get("conversations", [])
        if len(turns) < 2 or turns[0].get("from") != "human" or turns[1].get("from") != "gpt":
            continue
        prompt, answer = turns[0].get("value"), turns[1].get("value")
        if not isinstance(prompt, str) or not isinstance(answer, str) or not prompt.strip() or not answer.strip():
            continue
        valid.append(item)
    rng = random.Random(SEED)
    rng.shuffle(valid)
    selected, lengths = [], []
    for item in valid:
        pair = item["conversations"][:2]
        inp = len(tok.encode(pair[0]["value"], add_special_tokens=False))
        out = len(tok.encode(pair[1]["value"], add_special_tokens=False))
        if 32 <= inp <= 1024 and 16 <= out <= 512:
            selected.append({"id": item["id"], "conversations": pair})
            lengths.append({"id": item["id"], "input_tokens": inp, "reference_output_tokens": out})
            if len(selected) == COUNT:
                break
    if len(selected) < COUNT:
        raise RuntimeError(f"Only {len(selected)} eligible records; expected {COUNT}")
    dataset = OUT / "sharegpt_baseline.json"
    dataset.write_text(json.dumps(selected, ensure_ascii=False, indent=2) + "\n")
    (OUT / "lengths.json").write_text(json.dumps(lengths, ensure_ascii=False, indent=2) + "\n")
    ordered = list(selected)
    random.Random(SEED).shuffle(ordered)
    lookup = {x["id"]: x for x in lengths}
    requests = [lookup[x["id"]] for x in ordered[:100]]
    (OUT / "measured-requests.json").write_text(json.dumps({
        "selection": "vLLM 0.10.1 ShareGPTDataset seed=20261209; first 100 after shuffle",
        "requests": requests,
        "total_input_tokens": sum(x["input_tokens"] for x in requests),
        "total_output_tokens": sum(x["reference_output_tokens"] for x in requests),
    }, ensure_ascii=False, indent=2) + "\n")
    def percentile(values, p):
        values = sorted(values)
        return values[min(len(values) - 1, int((len(values) - 1) * p))]
    summary = {
        "seed": SEED, "raw_count": len(raw), "valid_first_pair_count": len(valid),
        "selected_count": len(selected), "raw_sha256": sha256(RAW),
        "dataset_sha256": sha256(dataset), "tokenizer_sha256": sha256(MODEL / "tokenizer.json"),
        "input_tokens": {"p50": percentile([x["input_tokens"] for x in lengths], .5), "p90": percentile([x["input_tokens"] for x in lengths], .9), "p99": percentile([x["input_tokens"] for x in lengths], .99)},
        "reference_output_tokens": {"p50": percentile([x["reference_output_tokens"] for x in lengths], .5), "p90": percentile([x["reference_output_tokens"] for x in lengths], .9), "p99": percentile([x["reference_output_tokens"] for x in lengths], .99)},
    }
    (OUT / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
