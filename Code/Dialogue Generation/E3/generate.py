"""E3: online answer validation with a dedicated repair agent.

After every patient answer:
  1. the RoBERTa validator labels the answer (Correct or one of five error types);
  2. if it is erroneous, the Repair Agent selects one of six repair strategies;
  3. the strategy-specific prompt produces the doctor's repair turn;
  4. the patient answers the repair, and that answer replaces the erroneous one in the
     history the Doctor sees from then on.
The Doctor itself uses the plain persona prompt, as in E1.

Each output turn adds:
    answer_validation   {"RoBERTa": label}
    repair_strategy     strategy code, or null when no repair was triggered
    repair_turn         doctor's repair utterance
    repaired_answer     patient's answer to the repair

Example (E3 was run on the 51 test cases):
    python "Code/Dialogue Generation/E3/generate.py" --provider gpt \
        --summaries-dir case_descriptions --case-dir Data/E3/GPT \
        --roberta-model-dir path/to/roberta_model --output-dir outputs/E3/GPT
"""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    TurnRecord,
    agent_doctor,
    agent_patient,
    base_parser,
    format_history,
    run_cli,
    run_dialogue,
)
from prompts import REPAIR_AGENT_PROMPT, REPAIR_STRATEGIES, strategy_prompt  # noqa: E402
from roberta_validator import RobertaValidator  # noqa: E402

# Number of injected errors K per dialogue, by domain (same as E1).
FIXED_K = {"RES": 3, "CAR": 1, "GAS": 1, "GEN": 1}
RES_K1_FROM = 142


def k_for_case(case, rng: random.Random) -> int:
    if case.domain == "RES" and int(re.sub(r"\D", "", case.case_id) or 0) >= RES_K1_FROM:
        return 1
    return FIXED_K.get(case.domain) or rng.choice([1, 2, 3])


def agent_repair_selector(llm, error_type: str, question: str, answer: str, history) -> str:
    prompt = REPAIR_AGENT_PROMPT.format(
        error_type=error_type,
        doctor_question=question,
        patient_response=answer,
        conversation_history=format_history(history),
    )
    reply = llm.chat(None, prompt, temperature=0.3, max_tokens=64)
    match = re.search(r"Selected strategy:\s*<?\s*([A-Za-z]+)", reply, flags=re.IGNORECASE)
    code = match.group(1).upper() if match else ""
    if code not in REPAIR_STRATEGIES:
        found = [c for c in REPAIR_STRATEGIES if re.search(rf"\b{c}\b", reply)]
        code = found[0] if found else "CSI"
    return code


def agent_repair_turn(llm, code: str, error_type: str, question: str, answer: str, history) -> str:
    prompt = strategy_prompt(
        code,
        error_type=error_type,
        patient_response=answer,
        doctor_question=question,
        conversation_history=format_history(history),
    )
    return llm.chat(None, prompt, temperature=0.2, max_tokens=128).strip().strip('"').strip()


def make_generate(validator: RobertaValidator):
    def generate(llm, case, error_plan):
        def ask(history, t, complete_check, missing_detail):
            return agent_doctor(llm, case, history, t, complete_check=complete_check, missing_detail=missing_detail)

        def on_turn(t, question, answer, injected, history):
            label = validator.predict(history + [(question, answer)])
            record = TurnRecord(t, question, answer, injected, {
                "answer_validation": {"RoBERTa": label},
                "repair_strategy": None,
                "repair_turn": None,
                "repaired_answer": None,
            })
            if label == "Correct":
                return record, history + [(question, answer)]

            code = agent_repair_selector(llm, label, question, answer, history)
            repair = agent_repair_turn(llm, code, label, question, answer, history)
            # The patient sees its erroneous answer and the repair, and answers without injected noise.
            repaired = agent_patient(llm, case, history + [(question, answer)], repair)
            record.extra.update({"repair_strategy": code, "repair_turn": repair, "repaired_answer": repaired})
            return record, history + [(question, repaired)]

        return run_dialogue(llm, case, error_plan, ask=ask, on_turn=on_turn)

    return generate


if __name__ == "__main__":
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--roberta-model-dir", type=Path, required=True,
                        help="Fine-tuned RoBERTa answer validator (Hugging Face model folder)")
    args = parser.parse_args()
    run_cli(args, experiment="E3", k_for_case=k_for_case, generate=make_generate(RobertaValidator(args.roberta_model_dir)))
