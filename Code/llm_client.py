"""Minimal LLM client shared by dialogue generation and answer validation.

Backends
  openai   OpenAI chat models (GPT-4o).                     Needs OPENAI_API_KEY.
  gemini   Google Gemini models (Gemini 2.5 Flash).          Needs GOOGLE_API_KEY.
  vllm     Any OpenAI-compatible server (vLLM, TGI, Together, ...), used for
           Llama-2-7B and Mixtral-8x7B. Pass --base-url; key from OPENAI_COMPAT_API_KEY.
  hf       Local Hugging Face transformers model (Llama-2-7B, Mixtral-8x7B).

API keys are read from the environment or from a `.env` file at the repository root
(see `.env.example`). Never commit real keys.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Model aliases used in the paper.
MODEL_ALIASES: dict[str, tuple[str, str]] = {
    "gpt": ("openai", "gpt-4o"),
    "gemini": ("gemini", "gemini-2.5-flash"),
    "llama": ("hf", "meta-llama/Llama-2-7b-chat-hf"),
    "mixtral": ("hf", "mistralai/Mixtral-8x7B-Instruct-v0.1"),
}

MAX_RETRIES = 5
RETRY_DELAY = 2.0


def _load_dotenv() -> None:
    env_file = REPO_ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))


def _require_key(name: str) -> str:
    _load_dotenv()
    key = os.environ.get(name, "").strip()
    if not key:
        raise RuntimeError(f"Missing {name}. Set it in the environment or in {REPO_ROOT / '.env'}.")
    return key


class LLMClient:
    """`client.chat(system, user)` returns the model's text reply."""

    def __init__(self, backend: str, model: str, *, base_url: str | None = None) -> None:
        self.backend = backend
        self.model = model
        if backend == "openai":
            from openai import OpenAI

            self._client = OpenAI(api_key=_require_key("OPENAI_API_KEY"))
        elif backend == "vllm":
            from openai import OpenAI

            if not base_url:
                raise RuntimeError("The vllm backend needs --base-url (e.g. http://localhost:8000/v1).")
            _load_dotenv()
            self._client = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_COMPAT_API_KEY", "EMPTY"))
        elif backend == "gemini":
            import google.generativeai as genai

            genai.configure(api_key=_require_key("GOOGLE_API_KEY"))
            self._genai = genai
        elif backend == "hf":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._torch = torch
            self._tokenizer = AutoTokenizer.from_pretrained(model)
            self._model = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto", device_map="auto")
        else:
            raise ValueError(f"Unknown backend {backend!r}")

    @classmethod
    def from_alias(cls, name: str, *, model: str | None = None, backend: str | None = None,
                   base_url: str | None = None) -> "LLMClient":
        default_backend, default_model = MODEL_ALIASES.get(name, (backend or "openai", name))
        return cls(backend or default_backend, model or default_model, base_url=base_url)

    def chat(self, system: str | None, user: str, *, temperature: float = 0.7, max_tokens: int = 512) -> str:
        last_err: Exception | None = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                text = self._chat_once(system, user, temperature, max_tokens).strip()
                if text:
                    return text
                raise RuntimeError("empty response")
            except Exception as exc:  # network errors, rate limits, empty or blocked replies
                last_err = exc
                time.sleep(RETRY_DELAY * attempt)
        raise RuntimeError(f"{self.backend}:{self.model} failed after {MAX_RETRIES} attempts: {last_err}")

    def _chat_once(self, system: str | None, user: str, temperature: float, max_tokens: int) -> str:
        if self.backend in ("openai", "vllm"):
            messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
            response = self._client.chat.completions.create(
                model=self.model, messages=messages, temperature=temperature, max_tokens=max_tokens
            )
            return response.choices[0].message.content or ""

        if self.backend == "gemini":
            model = self._genai.GenerativeModel(self.model, system_instruction=system or None)
            response = model.generate_content(
                user, generation_config={"temperature": temperature, "max_output_tokens": max_tokens}
            )
            parts = [p.text for c in (response.candidates or []) for p in (c.content.parts or []) if p.text]
            return "".join(parts)

        # hf: some chat templates (e.g. Mixtral) reject a system role, so fold it into the user turn.
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}] if system else [
            {"role": "user", "content": user}
        ]
        try:
            input_ids = self._tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
        except Exception:
            merged = f"{system}\n\n{user}" if system else user
            input_ids = self._tokenizer.apply_chat_template(
                [{"role": "user", "content": merged}], add_generation_prompt=True, return_tensors="pt"
            )
        input_ids = input_ids.to(self._model.device)
        with self._torch.no_grad():
            output = self._model.generate(
                input_ids,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                top_p=None,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        return self._tokenizer.decode(output[0, input_ids.shape[-1]:], skip_special_tokens=True)
