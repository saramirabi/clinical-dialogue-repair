"""Online RoBERTa answer validator used in E3.

The model is a fine-tuned `RobertaForSequenceClassification` that labels the latest
patient answer as Correct or one of the five error types. Its input is the dialogue so far,
written as cumulative blocks " </s> Q: <doctor> A: <patient>", ending with the turn to judge.
"""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["Correct", "Contradiction", "Incomplete", "Irrelevant", "Too Much Information", "Vague"]
_CANONICAL = {label.lower(): label for label in LABELS}


def build_input(history: list[tuple[str, str]]) -> str:
    return "".join(f" </s> Q: {q} A: {a}" for q, a in history).strip()


class RobertaValidator:
    def __init__(self, model_dir: Path | str) -> None:
        model_dir = Path(model_dir)
        if not model_dir.exists():
            raise FileNotFoundError(f"RoBERTa model not found at {model_dir}")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        # Keep the most recent turns when the dialogue exceeds 512 tokens: the last turn is the one judged.
        self.tokenizer.truncation_side = "left"
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        id2label = self.model.config.id2label or {}
        self.id2label = {
            int(i): _CANONICAL.get(str(name).lower(), LABELS[int(i)] if int(i) < len(LABELS) else str(name))
            for i, name in id2label.items()
        } or dict(enumerate(LABELS))

    @torch.no_grad()
    def predict(self, history: list[tuple[str, str]]) -> str:
        """Label of the last (doctor, patient) pair in `history`."""
        encoded = self.tokenizer(
            build_input(history), truncation=True, max_length=512, return_tensors="pt"
        ).to(self.device)
        pred = int(self.model(**encoded).logits.argmax(dim=-1).item())
        return self.id2label.get(pred, "Correct")
