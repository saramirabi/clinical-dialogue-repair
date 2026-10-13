"""E1: intrinsic repair awareness (baseline).

The Doctor receives only its clinical persona prompt. It is not told that patient answers
may be erroneous and is given no repair instructions; any repair it initiates is intrinsic.

Example:
    python "Code/Dialogue Generation/E1/generate.py" --provider gpt \
        --summaries-dir case_descriptions --output-dir outputs/E1/GPT
"""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import Case, agent_doctor, base_parser, run_cli, run_dialogue  # noqa: E402

# Number of injected errors K per dialogue, by domain. RES0142 onwards use K=1.
FIXED_K = {"RES": 3, "CAR": 1, "GAS": 1, "GEN": 1}
RES_K1_FROM = 142


def k_for_case(case: Case, rng: random.Random) -> int:
    if case.domain == "RES" and int(re.sub(r"\D", "", case.case_id) or 0) >= RES_K1_FROM:
        return 1
    return FIXED_K.get(case.domain) or rng.choice([1, 2, 3])


def generate(llm, case, error_plan):
    def ask(history, t, complete_check, missing_detail):
        return agent_doctor(llm, case, history, t, complete_check=complete_check, missing_detail=missing_detail)

    return run_dialogue(llm, case, error_plan, ask=ask)


if __name__ == "__main__":
    args = base_parser(__doc__.splitlines()[0]).parse_args()
    run_cli(args, experiment="E1", k_for_case=k_for_case, generate=generate)
