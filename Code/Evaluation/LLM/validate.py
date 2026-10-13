"""Few-shot LLM answer validation (GPT-4o, Gemini 2.5 Flash, Llama-2-7B, Mixtral-8x7B).

Two-step protocol, applied to every patient turn of every dialogue:
  1. Binary Classifier   -> "Accuracy: Correct" or "Accuracy: Incorrect"
  2. Error-Type Classifier, only for turns judged Incorrect
                         -> "Error Type: <Contradiction | Incomplete | Too Much Information | Irrelevant | Vague>"
The final label of a turn is "Correct" or the predicted error type. Each call sees the
conversation up to the turn being judged; prompts are in Code/prompts.py.

Examples:
    # API models
    python Code/Evaluation/LLM/validate.py --model gpt     --data Data/E1/Human/test
    python Code/Evaluation/LLM/validate.py --model gemini  --data Data/E1/GPT/test

    # Open models, locally with transformers ...
    python Code/Evaluation/LLM/validate.py --model llama   --data Data/E1/Gemini/test
    # ... or through an OpenAI-compatible server (e.g. `vllm serve mistralai/Mixtral-8x7B-Instruct-v0.1`)
    python Code/Evaluation/LLM/validate.py --model mixtral --backend vllm --base-url http://localhost:8000/v1 \
        --data Data/E1/Gemini/test

Predictions are written to <output-dir>/<FILENAME>.json; existing files are skipped, so an
interrupted run can be resumed. Score them with evaluate.py.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))

from llm_client import MODEL_ALIASES, LLMClient  # noqa: E402
from prompts import BINARY_CLASSIFIER_PROMPT, ERROR_LABELS, ERROR_TYPE_CLASSIFIER_PROMPT, VALIDATION_INPUT  # noqa: E402

VALIDATOR_NAMES = {
    "gpt": "GPT-4o",
    "gemini": "Gemini-2.5-Flash",
    "llama": "Llama-2-7B",
    "mixtral": "Mixtral-8x7B",
}


def parse_accuracy(text: str) -> str | None:
    match = re.search(r"Accuracy:\s*\**\s*(Correct|Incorrect)", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).capitalize()
    lowered = text.lower()
    if "incorrect" in lowered:
        return "Incorrect"
    if "correct" in lowered:
        return "Correct"
    return None


def parse_error_type(text: str) -> str | None:
    match = re.search(r"Error Type:\s*\**\s*([A-Za-z ]+)", text, flags=re.IGNORECASE)
    candidates = [match.group(1)] if match else []
    candidates.append(text)
    for candidate in candidates:
        for label in sorted(ERROR_LABELS, key=len, reverse=True):
            if label.lower() in candidate.lower():
                return label
    return None


def format_history(turns: list[dict]) -> str:
    if not turns:
        return "(none)"
    return "\n".join(f"Doctor: {t['doctor']}\nPatient: {t['patient']}" for t in turns)


def validate_turn(llm: LLMClient, history: list[dict], turn: dict) -> dict:
    user = VALIDATION_INPUT.format(
        conversation_history=format_history(history),
        doctor_question=turn["doctor"],
        patient_response=turn["patient"],
    )
    binary_raw = llm.chat(BINARY_CLASSIFIER_PROMPT, user, temperature=0.0, max_tokens=16)
    accuracy = parse_accuracy(binary_raw)
    result = {"accuracy": accuracy, "error_type": None, "binary_raw": binary_raw}
    if accuracy == "Incorrect":
        type_raw = llm.chat(ERROR_TYPE_CLASSIFIER_PROMPT, user, temperature=0.0, max_tokens=24)
        result["error_type"] = parse_error_type(type_raw)
        result["error_type_raw"] = type_raw
    # An unparsable binary reply counts as Correct; an Incorrect turn with an unparsable type keeps "Incorrect".
    result["label"] = "Correct" if accuracy != "Incorrect" else (result["error_type"] or "Incorrect")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-step few-shot LLM answer validation.")
    parser.add_argument("--model", choices=sorted(MODEL_ALIASES), required=True)
    parser.add_argument("--model-id", help="Override the model id (default: see Code/llm_client.py)")
    parser.add_argument("--backend", choices=["openai", "gemini", "vllm", "hf"], help="Override the backend")
    parser.add_argument("--base-url", help="OpenAI-compatible endpoint for --backend vllm")
    parser.add_argument("--data", type=Path, required=True, help="Folder of dialogue JSON files, e.g. Data/E1/Human/test")
    parser.add_argument("--output-dir", type=Path,
                        help="Default: Code/Evaluation/LLM/outputs/<model>/<dataset>_<split>")
    parser.add_argument("--limit", type=int, help="Validate only the first N dialogues")
    args = parser.parse_args()

    llm = LLMClient.from_alias(args.model, model=args.model_id, backend=args.backend, base_url=args.base_url)
    out_dir = args.output_dir or Path(__file__).resolve().parent / "outputs" / args.model / f"{args.data.parent.name}_{args.data.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(args.data.glob("*.json"))[: args.limit]
    print(f"{VALIDATOR_NAMES[args.model]} ({llm.backend}:{llm.model}) on {len(files)} dialogues -> {out_dir}")

    for path in files:
        out = out_dir / path.name
        if out.exists():
            continue
        dialogue = json.loads(path.read_text(encoding="utf-8"))
        turns = sorted(dialogue["turns"], key=lambda t: t["turn"])
        rows = []
        for i, turn in enumerate(turns):
            result = validate_turn(llm, turns[:i], turn)
            rows.append({"turn": turn["turn"], "ground_truth": turn.get("ground_truth"), **result})
        out.write_text(json.dumps({
            "filename": dialogue["filename"],
            "validator": VALIDATOR_NAMES[args.model],
            "model": llm.model,
            "turns": rows,
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        flagged = sum(r["label"] != "Correct" for r in rows)
        print(f"  {path.stem}: {len(rows)} turns, {flagged} flagged")


if __name__ == "__main__":
    main()
