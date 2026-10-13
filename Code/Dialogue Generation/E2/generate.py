"""E2: prompt-informed repair awareness.

The Doctor's persona prompt is extended with the four-step block (diagnose, decide,
select, generate) from Code/prompts.py. Before every question after the first, the Doctor
judges the patient's last answer, decides whether repair is needed, picks a repair strategy
itself and phrases its next question with it. No external validator is involved.

Each output turn records the Doctor's judgement of the previous answer:
    diagnosis_of_previous_answer, repair_needed, repair_strategy

Example:
    python "Code/Dialogue Generation/E2/generate.py" --provider gemini \
        --summaries-dir case_descriptions --output-dir outputs/E2/Gemini
"""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import (  # noqa: E402
    COMPLETE_TOKEN,
    Case,
    agent_doctor,
    base_parser,
    clean_utterance,
    format_history,
    plain_turn,
    run_cli,
    run_dialogue,
)
from prompts import DOCTOR_FOLLOWUP_PROMPT, ERROR_CODE_TO_LABEL, ERROR_LABELS, REPAIR_STRATEGIES, e2_doctor_prompt  # noqa: E402

# Number of injected errors K per dialogue: RES dialogues get 2, the others 0 or 1.
FIXED_K = {"RES": 2}
MAX_TURNS = {"MSK": 35}


def k_for_case(case: Case, rng: random.Random) -> int:
    return FIXED_K.get(case.domain) or rng.choice([0, 1])


def step_block(text: str, tag: str) -> str:
    match = re.search(rf"<{tag}>(.*?)(?=</{tag}>|<step\d|\Z)", text, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1) if match else ""


def parse_reply(text: str) -> dict:
    """Extract the four steps from the Doctor's reply."""
    step1 = step_block(text, "step1_diagnose") or text.split("Repair needed", 1)[0]
    diagnosis = "NONE"
    codes = re.findall(r"\b(NONE|CNT|INCM|TMI|IRR|VAG)\b", step1)
    if codes:
        diagnosis = ERROR_CODE_TO_LABEL.get(codes[-1], "NONE")
    else:
        names = [label for label in ERROR_LABELS if label.lower() in step1.lower()]
        if names:
            diagnosis = names[-1]

    needed = re.search(r"Repair needed:\s*\[?\s*(yes|no)", text, flags=re.IGNORECASE)
    repair_needed = bool(needed and needed.group(1).lower() == "yes")

    strategy = None
    selected = re.search(r"Selected strategy:\s*\[?\"?\s*([A-Za-z]+)", text, flags=re.IGNORECASE)
    if selected and selected.group(1).upper() in REPAIR_STRATEGIES:
        strategy = selected.group(1).upper()

    question_match = re.search(r"Question:\s*(.+)", step_block(text, "step4_generate") or text, flags=re.IGNORECASE | re.DOTALL)
    question = clean_utterance(question_match.group(1)) if question_match else clean_utterance(text.splitlines()[-1])
    if COMPLETE_TOKEN in question.upper():
        question = COMPLETE_TOKEN

    return {
        "diagnosis_of_previous_answer": diagnosis,
        "repair_needed": repair_needed and strategy is not None,
        "repair_strategy": strategy if repair_needed else None,
        "question": question,
    }


def e2_task(complete_check: bool, missing_detail: str | None) -> str:
    task = (
        "Follow Steps 1–4. Write each step's output inside its tag "
        "(<step1_diagnose>...</step1_diagnose>, <step2_decide>...</step2_decide>, "
        "<step3_select>...</step3_select>, <step4_generate>...</step4_generate>) "
        "and end Step 4 with: Question: <your next question>"
    )
    if missing_detail:
        task += "\nIf repair is not needed: " + DOCTOR_FOLLOWUP_PROMPT.format(missing_detail=missing_detail)
    if complete_check:
        task += f"\nIf repair is not needed and the history is fully explored, write Question: {COMPLETE_TOKEN}"
    return task


def generate(llm, case, error_plan):
    judgements: dict[int, dict] = {}

    def ask(history, t, complete_check, missing_detail):
        if t == 1:
            return agent_doctor(llm, case, history, t)
        last_doctor, last_patient = history[-1]
        user = (
            f"Conversation so far:\n{format_history(history)}\n\n"
            f"LAST EXCHANGE:\nDoctor: {last_doctor}\nPatient: {last_patient}\n\n"
            f"{e2_task(complete_check, missing_detail)}"
        )
        parsed = parse_reply(llm.chat(e2_doctor_prompt(case.domain), user, temperature=0.6, max_tokens=1024))
        judgements[t] = parsed
        return parsed["question"]

    def on_turn(t, question, answer, injected, history):
        record, history = plain_turn(t, question, answer, injected, history)
        judgement = judgements.get(t, {})
        record.extra = {key: judgement.get(key) for key in ("diagnosis_of_previous_answer", "repair_needed", "repair_strategy")}
        return record, history

    return run_dialogue(llm, case, error_plan, ask=ask, on_turn=on_turn, max_turns=MAX_TURNS.get(case.domain, 50))


if __name__ == "__main__":
    args = base_parser(__doc__.splitlines()[0]).parse_args()
    run_cli(args, experiment="E2", k_for_case=k_for_case, generate=generate)
