"""Accuracy of a LogicBridge output file, optionally next to other result
files on exactly the same ids.

    python -m logicbridge.evaluate out.jsonl [--compare other.jsonl ...]

Failed / missing predictions count as wrong.
"""

import json
import argparse
from collections import Counter, defaultdict

LABELS = ["True", "False", "Uncertain"]
_NORM = {"true": "True", "false": "False", "uncertain": "Uncertain", "unknown": "Uncertain"}


def norm(label):
    return _NORM.get(str(label).strip().lower()) if label is not None else None


def load(path):
    """id (as str) -> record; the last record per id wins."""
    recs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rid = r.get("id", r.get("example_id"))
                if rid is not None:
                    recs[str(rid)] = r
    return recs


def report(name, recs, ids, gold):
    n = len(ids)
    if not n:
        print(f"\n== {name}\n   no labeled examples")
        return
    correct = sum(norm(recs.get(i, {}).get("pred")) == gold[i] for i in ids)
    failed = sum(recs.get(i, {}).get("status") == "failed" or i not in recs for i in ids)
    print(f"\n== {name}\n   accuracy {correct}/{n} = {correct / n:.3f}   (failed/missing: {failed})")
    per = defaultdict(lambda: [0, 0])
    conf = defaultdict(Counter)
    for i in ids:
        p = norm(recs.get(i, {}).get("pred")) or "FAILED"
        per[gold[i]][0] += 1
        per[gold[i]][1] += p == gold[i]
        conf[gold[i]][p] += 1
    for lab in LABELS:
        if per[lab][0]:
            t, c = per[lab]
            print(f"   gold {lab:9}: {c}/{t} = {c / t:.2f}   predicted as {dict(conf[lab])}")
    succ = [recs[i].get("success") for i in ids if i in recs and "success" in recs[i]]
    if succ:
        print(f"   abduction success rate: {sum(bool(s) for s in succ)}/{len(succ)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output_file")
    ap.add_argument("--compare", nargs="*", default=[],
                    help="other result files (with an id field), scored on the same ids")
    args = ap.parse_args()

    main_recs = load(args.output_file)
    gold = {i: norm(r.get("label")) for i, r in main_recs.items() if norm(r.get("label"))}
    ids = sorted(gold, key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else 0, x))
    report(args.output_file, main_recs, ids, gold)
    for path in args.compare:
        other = load(path)
        if not other:
            print(f"\n== {path}\n   no id field: cannot align with the ids, skipped")
            continue
        report(path, other, ids, gold)


if __name__ == "__main__":
    main()
