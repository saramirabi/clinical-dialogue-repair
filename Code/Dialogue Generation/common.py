"""Components shared by the E1, E2 and E3 dialogue generators.

Each generator simulates a doctor–patient history-taking consultation from a case
description. The Patient agent answers from the case; at K pre-sampled turns the Noisy
Patient replaces it and injects one of the five error types. Once the Doctor considers the
history complete, the Summariser lists case details that were never elicited and the Doctor
asks follow-up questions for them.

Prompts live in Code/prompts.py; this module only fills them in and parses replies.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from llm_client import LLMClient  # noqa: E402
from prompts import (  # noqa: E402
    DOCTOR_FOLLOWUP_PROMPT,
    ERROR_LABELS,
    NOISY_PATIENT_PROMPT,
    PATIENT_PROMPT,
    SUMMARISER_PROMPT,
    doctor_prompt,
)

T_MIN = 15  # minimum number of doctor–patient turns; errors are injected within these
MAX_EXTRA_TURNS = 20  # turns allowed after T_MIN before the history is closed
MAX_GAP_TURNS = 5  # follow-up turns driven by the Summariser
MAX_TOTAL_TURNS = 50
COMPLETE_TOKEN = "HISTORY_COMPLETE"

# Global targets for the injected error types across the whole synthetic corpus.
ERROR_TARGETS: dict[str, int] = {
    "Contradiction": 106,
    "Incomplete": 104,
    "Irrelevant": 116,
    "Too Much Information": 113,
    "Vague": 135,
}

DATASET_NAMES = {"openai": "Synthetic (GPT-4o)", "gemini": "Synthetic (Gemini 2.5-Flash)"}

History = list[tuple[str, str]]


# ---------------------------------------------------------------------------
# Formatting and parsing
# ---------------------------------------------------------------------------


def format_history(history: History) -> str:
    if not history:
        return "(none)"
    return "\n".join(f"Doctor: {d}\nPatient: {p}" for d, p in history)


def clean_utterance(text: str) -> str:
    """First non-empty line, without labels or surrounding quotes."""
    for line in text.strip().splitlines():
        line = re.sub(r"^(doctor|question|patient)\s*:\s*", "", line.strip(), flags=re.IGNORECASE)
        line = line.strip().strip('"').strip("'").strip()
        if line:
            return line
    return text.strip()


def normalize_question(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower().rstrip("?.!"))


def parse_missing_details(text: str) -> list[str]:
    """Summariser output: one missing detail per line, or NONE."""
    details, seen = [], set()
    for line in text.splitlines():
        value = line.strip().lstrip("-•*0123456789.) ").strip()
        if not value or value.upper().rstrip(".") == "NONE" or value.startswith("```"):
            continue
        key = value.lower()
        if key not in seen:
            seen.add(key)
            details.append(value)
    return details


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

DOMAIN_FROM_PREFIX = {"RES": "RES", "MSK": "MSK", "GAS": "GAS", "CAR": "CAR", "DER": "DERM", "GEN": "GEN"}


def domain_of(case_id: str) -> str:
    return DOMAIN_FROM_PREFIX.get(case_id[:3].upper(), "GEN")


@dataclass
class Case:
    case_id: str
    summary: str

    @property
    def domain(self) -> str:
        return domain_of(self.case_id)


def load_cases(summaries_dir: Path, case_ids: list[str] | None = None) -> list[Case]:
    """Case descriptions are text files named <CASE_ID>.txt or <CASE_ID>_summarize.txt,
    either flat or in per-domain sub-folders."""
    files: dict[str, Path] = {}
    for path in sorted(summaries_dir.rglob("*.txt")):
        files.setdefault(path.stem.replace("_summarize", ""), path)
    wanted = case_ids or sorted(files)
    missing = [c for c in wanted if c not in files]
    if missing:
        raise SystemExit(f"No case description found for: {', '.join(missing)}")
    return [Case(c, files[c].read_text(encoding="utf-8").strip()) for c in wanted]


def case_ids_from_args(args: argparse.Namespace) -> list[str] | None:
    ids: list[str] = []
    if args.cases:
        ids += [c.strip() for c in args.cases.split(",") if c.strip()]
    if args.case_dir:
        ids += sorted(p.stem for p in Path(args.case_dir).glob("*.json"))
    return ids or None


# ---------------------------------------------------------------------------
# Error injection plan
# ---------------------------------------------------------------------------


class ErrorBalancer:
    """Assigns error types so that corpus-level counts converge to ERROR_TARGETS."""

    def __init__(self, output_dir: Path, targets: dict[str, int] = ERROR_TARGETS) -> None:
        self.target = dict(targets)
        self.actual: Counter[str] = Counter()
        for path in output_dir.glob("*.json"):
            for turn in json.loads(path.read_text(encoding="utf-8")).get("turns", []):
                if turn.get("injected_error"):
                    self.actual[turn["injected_error"]] += 1

    def pick(self, k: int) -> list[str]:
        chosen: list[str] = []
        for _ in range(k):
            pool = [label for label in self.target if label not in chosen] or list(self.target)
            best = max(pool, key=lambda label: self.target[label] - self.actual[label])
            chosen.append(best)
            self.actual[best] += 1
        return chosen

    def report(self) -> str:
        rows = [f"  {label:22s} {self.actual[label]:4d} / {self.target[label]:4d}" for label in self.target]
        return "Injected errors (actual / target):\n" + "\n".join(rows)


def sample_error_plan(k: int, rng: random.Random, balancer: ErrorBalancer) -> dict[int, str]:
    """Choose k turns in 1..T_MIN and an error type for each."""
    if k <= 0:
        return {}
    turns = sorted(rng.sample(range(1, T_MIN + 1), k))
    return dict(zip(turns, balancer.pick(k)))


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------


def doctor_task(turn_index: int, *, complete_check: bool = False, missing_detail: str | None = None) -> str:
    if missing_detail:
        return DOCTOR_FOLLOWUP_PROMPT.format(missing_detail=missing_detail) + "\nOutput only the question."
    if turn_index == 1:
        return "This is the start of the consultation. Ask your first question. Output only the question."
    if complete_check:
        return (
            f"If the history is now fully explored, reply with exactly {COMPLETE_TOKEN}. "
            "Otherwise ask your next question. Output only the question."
        )
    return "Ask your next question. Output only the question."


def agent_doctor(llm: LLMClient, case: Case, history: History, turn_index: int, *,
                 complete_check: bool = False, missing_detail: str | None = None) -> str:
    """Return the next question, or COMPLETE_TOKEN."""
    user = (
        f"Conversation so far:\n{format_history(history)}\n\n"
        f"{doctor_task(turn_index, complete_check=complete_check, missing_detail=missing_detail)}"
    )
    reply = llm.chat(doctor_prompt(case.domain), user, temperature=0.6)
    return COMPLETE_TOKEN if COMPLETE_TOKEN in reply.upper() else clean_utterance(reply)


def agent_patient(llm: LLMClient, case: Case, history: History, doctor_question: str) -> str:
    prompt = PATIENT_PROMPT.format(
        case_summary=case.summary,
        conversation_history=format_history(history),
        doctor_question=doctor_question,
    )
    return clean_utterance(llm.chat(None, prompt, temperature=0.8))


def agent_noisy_patient(llm: LLMClient, case: Case, history: History, doctor_question: str, error_type: str) -> str:
    prompt = NOISY_PATIENT_PROMPT.format(
        case_summary=case.summary,
        conversation_history=format_history(history),
        doctor_question=doctor_question,
        error_type=error_type,
    )
    return clean_utterance(llm.chat(None, prompt, temperature=0.85))


def agent_summariser(llm: LLMClient, case: Case, history: History) -> list[str]:
    prompt = SUMMARISER_PROMPT.format(case_summary=case.summary, conversation_transcript=format_history(history))
    return parse_missing_details(llm.chat(None, prompt, temperature=0.0, max_tokens=2048))


# ---------------------------------------------------------------------------
# Dialogue loop
# ---------------------------------------------------------------------------


@dataclass
class TurnRecord:
    turn: int
    doctor: str
    patient: str
    injected_error: str | None = None
    extra: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        row = asdict(self)
        row.pop("extra")
        row.update(self.extra)
        return row


# A turn hook receives (turn_index, doctor_question, patient_answer, injected_error, history-before-turn)
# and returns (TurnRecord, history-after-turn). E1 uses the default; E3 adds validation and repair.
TurnHook = Callable[[int, str, str, str | None, History], tuple[TurnRecord, History]]


def plain_turn(t: int, question: str, answer: str, injected: str | None, history: History) -> tuple[TurnRecord, History]:
    return TurnRecord(t, question, answer, injected), history + [(question, answer)]


def run_dialogue(
    llm: LLMClient,
    case: Case,
    error_plan: dict[int, str],
    *,
    ask: Callable[[History, int, bool, str | None], str],
    on_turn: TurnHook = plain_turn,
    max_turns: int = MAX_TOTAL_TURNS,
) -> tuple[list[TurnRecord], list[str]]:
    """Main loop shared by all experiments.

    `ask(history, turn_index, complete_check, missing_detail)` produces the doctor's next
    question (or COMPLETE_TOKEN). Returns the turn records and the case details still missing.
    """
    records: list[TurnRecord] = []
    history: History = []
    asked: set[str] = set()

    def play(t: int, question: str) -> None:
        nonlocal history
        injected = error_plan.get(t)
        if injected:
            answer = agent_noisy_patient(llm, case, history, question, injected)
        else:
            answer = agent_patient(llm, case, history, question)
        record, history = on_turn(t, question, answer, injected, history)
        records.append(record)
        asked.add(normalize_question(question))

    t = 1
    while t <= max_turns and t <= T_MIN + MAX_EXTRA_TURNS:
        question = ask(history, t, t > T_MIN, None)
        if question == COMPLETE_TOKEN or normalize_question(question) in asked:
            break
        play(t, question)
        t += 1

    missing = agent_summariser(llm, case, history)
    gap_turns = 0
    while missing and gap_turns < MAX_GAP_TURNS and t <= max_turns:
        question = ask(history, t, False, missing[0])
        if question == COMPLETE_TOKEN or normalize_question(question) in asked:
            missing = missing[1:]
            continue
        play(t, question)
        t += 1
        gap_turns += 1
        missing = agent_summariser(llm, case, history)

    return records, missing


# ---------------------------------------------------------------------------
# CLI and output
# ---------------------------------------------------------------------------


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--provider", choices=["gpt", "gemini"], required=True,
                        help="LLM that plays every agent (GPT-4o or Gemini 2.5 Flash)")
    parser.add_argument("--model", help="Override the provider's default model id")
    parser.add_argument("--summaries-dir", type=Path, required=True,
                        help="Folder of case descriptions (<CASE_ID>.txt or <CASE_ID>_summarize.txt)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cases", help="Comma-separated case ids (default: every case in --summaries-dir)")
    parser.add_argument("--case-dir", help="Use the case ids of the *.json files in this folder, e.g. Data/E1/GPT/test")
    parser.add_argument("--k-errors", type=int, choices=[0, 1, 2, 3], help="Force K injected errors per dialogue")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="Regenerate dialogues that already exist")
    return parser


def run_cli(
    args: argparse.Namespace,
    *,
    experiment: str,
    k_for_case: Callable[[Case, random.Random], int],
    generate: Callable[[LLMClient, Case, dict[int, str]], tuple[list[TurnRecord], list[str]]],
) -> None:
    llm = LLMClient.from_alias(args.provider, model=args.model)
    cases = load_cases(args.summaries_dir, case_ids_from_args(args))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    balancer = ErrorBalancer(args.output_dir)
    print(f"{experiment} | {llm.backend}:{llm.model} | {len(cases)} case(s)\n{balancer.report()}")

    for case in cases:
        out = args.output_dir / f"{case.case_id}.json"
        if out.exists() and not args.force:
            print(f"skip (exists): {out.name}")
            continue
        k = args.k_errors if args.k_errors is not None else k_for_case(case, rng)
        plan = sample_error_plan(k, rng, balancer)
        try:
            records, missing = generate(llm, case, plan)
        except Exception as exc:  # keep going on API failures; rerun later to fill gaps
            print(f"FAILED {case.case_id}: {exc}")
            continue
        doc = {
            "filename": case.case_id,
            "dataset": DATASET_NAMES[llm.backend],
            "experiment": experiment,
            "model": llm.model,
            "error_plan": {str(t): e for t, e in plan.items()},
            "remaining_missing_details": missing,
            "num_turns": len(records),
            "turns": [r.to_json() for r in records],
        }
        out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"saved {out.name}: {len(records)} turns, errors={plan}")

    print(balancer.report())
