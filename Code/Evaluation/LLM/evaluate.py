"""Score answer-validation predictions against the gold labels.

Two sources of predictions are supported:
  --data Data/E1/Human/test        the released `answer_validation` of all eight validators
  --pred Code/Evaluation/LLM/outputs/gpt/Human_test
                                    files written by validate.py (scored against their ground_truth)

Reported per validator:
  Binary (Correct vs Incorrect)   precision, recall and F1 of the Incorrect class, and macro-F1
  Error type                      per-type F1 over all turns and macro-F1 over the five types

Example:
    python Code/Evaluation/LLM/evaluate.py --data Data/E1/GPT/test
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from prompts import ERROR_LABELS  # noqa: E402


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def scores(gold: list[str], pred: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    gb = [g != "Correct" for g in gold]
    pb = [p != "Correct" for p in pred]
    inc = prf(sum(g and p for g, p in zip(gb, pb)), sum(p and not g for g, p in zip(gb, pb)),
              sum(g and not p for g, p in zip(gb, pb)))
    cor = prf(sum(not g and not p for g, p in zip(gb, pb)), sum(not p and g for g, p in zip(gb, pb)),
              sum(not g and p for g, p in zip(gb, pb)))
    out["Incorrect P"], out["Incorrect R"], out["Incorrect F1"] = inc
    out["Binary macro-F1"] = (inc[2] + cor[2]) / 2
    type_f1 = []
    for label in ERROR_LABELS:
        f1 = prf(sum(g == label and p == label for g, p in zip(gold, pred)),
                 sum(g != label and p == label for g, p in zip(gold, pred)),
                 sum(g == label and p != label for g, p in zip(gold, pred)))[2]
        out[f"{label} F1"] = f1
        type_f1.append(f1)
    out["Type macro-F1"] = sum(type_f1) / len(type_f1)
    return out


def load(args: argparse.Namespace) -> dict[str, tuple[list[str], list[str]]]:
    pairs: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    if args.data:
        for path in sorted(args.data.glob("*.json")):
            for turn in json.loads(path.read_text(encoding="utf-8"))["turns"]:
                for validator, label in (turn.get("answer_validation") or {}).items():
                    if label is None:
                        continue
                    pairs[validator][0].append(turn["ground_truth"])
                    pairs[validator][1].append(label)
    for pred_dir in args.pred or []:
        for path in sorted(pred_dir.glob("*.json")):
            doc = json.loads(path.read_text(encoding="utf-8"))
            for turn in doc["turns"]:
                pairs[doc["validator"]][0].append(turn["ground_truth"])
                pairs[doc["validator"]][1].append(turn["label"] if turn["label"] in ERROR_LABELS else
                                                  ("Correct" if turn["label"] == "Correct" else "Unknown"))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, help="Folder of released dialogues with answer_validation")
    parser.add_argument("--pred", type=Path, nargs="*", help="Folder(s) written by validate.py")
    parser.add_argument("--csv", type=Path, help="Also write the table to this CSV file")
    args = parser.parse_args()
    if not args.data and not args.pred:
        parser.error("give --data and/or --pred")

    rows = {name: scores(gold, pred) for name, (gold, pred) in load(args).items()}
    columns = ["Incorrect P", "Incorrect R", "Incorrect F1", "Binary macro-F1",
               *(f"{label} F1" for label in ERROR_LABELS), "Type macro-F1"]
    width = max(len(name) for name in rows) if rows else 10
    print(f"{'Validator':{width}s}  " + "  ".join(f"{c:>{max(len(c), 6)}s}" for c in columns))
    for name, row in rows.items():
        print(f"{name:{width}s}  " + "  ".join(f"{row[c]:>{max(len(c), 6)}.3f}" for c in columns))
    if args.csv:
        lines = [",".join(["Validator", *columns])]
        lines += [",".join([name, *(f"{row[c]:.4f}" for c in columns)]) for name, row in rows.items()]
        args.csv.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
