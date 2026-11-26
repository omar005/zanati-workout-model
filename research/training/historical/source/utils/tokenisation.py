"""Canonical Llama chat rendering shared by generation, SFT, DPO and evaluation.

Render a string, then encode with ``add_special_tokens=False``. A missing or
broken template, non-prefix token boundary, or malformed assistant terminator
is a hard error. There is no plain-text or full-prompt-loss fallback.
"""

from __future__ import annotations

import hashlib
import json

SYSTEM_PROMPT = (
    "You are a certified strength & conditioning specialist. "
    "Generate safe, personalized workout plans."
)
# Llama's template otherwise calls strftime_now(), changing token sequences
# across days. Keep one explicit date for this reproducible experiment.
CHAT_TEMPLATE_DATE = "17 Oct 2026"


class TokenisationError(ValueError):
    """The tokenizer cannot preserve the project's training contract."""


class SequenceTooLongError(TokenisationError):
    """A complete example does not fit; explicitly change limits or data."""


def has_chat_template(tokenizer) -> bool:
    template = getattr(tokenizer, "chat_template", None)
    return bool(template and str(template).strip())


def render_chat(tokenizer, messages: list[dict], add_generation_prompt=False) -> str:
    if not has_chat_template(tokenizer):
        raise TokenisationError("Tokenizer has no chat template; refusing a plain-text fallback.")
    try:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt,
            date_string=CHAT_TEMPLATE_DATE,
        )
    except Exception as exc:
        raise TokenisationError(f"Chat template failed: {exc}") from exc
    if not isinstance(text, str) or not text:
        raise TokenisationError("Chat template must render a nonempty string.")
    return text


def _encode(tokenizer, text: str) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
        raise TokenisationError("encode() must return a nonempty, flat list of token IDs.")
    return ids


def apply_chat_template_safe(tokenizer, messages: list[dict], add_generation_prompt=False) -> list[int]:
    """Compatibility entry point: strict rendering followed by encoding."""
    return _encode(tokenizer, render_chat(tokenizer, messages, add_generation_prompt))


def prompt_messages(prompt: str, system_prompt=SYSTEM_PROMPT) -> list[dict]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise TokenisationError("Prompt must be a nonempty string.")
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt.strip()},
    ]


def encode_prompt(tokenizer, prompt: str, system_prompt=SYSTEM_PROMPT) -> list[int]:
    return apply_chat_template_safe(tokenizer, prompt_messages(prompt, system_prompt), True)


def _eot_id(tokenizer) -> int:
    token_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if token_id is None or token_id == getattr(tokenizer, "unk_token_id", None):
        raise TokenisationError("Expected Llama <|eot_id|> token is missing.")
    return token_id


def encode_prompt_completion(
    tokenizer, prompt: str, response: str, system_prompt=SYSTEM_PROMPT,
    max_seq_length=4096, max_prompt_length=None,
) -> dict:
    """Return full IDs, exact prefix IDs and assistant-only completion IDs.

    The final assistant <|eot_id|> belongs to the completion. It is preserved
    exactly once; no EOS is appended by this module or the DPO adapter.
    """
    if not isinstance(response, str) or not response.strip():
        raise TokenisationError("Assistant response must be a nonempty string.")
    messages = prompt_messages(prompt, system_prompt)
    prompt_ids = apply_chat_template_safe(tokenizer, messages, True)
    full_ids = apply_chat_template_safe(
        tokenizer, messages + [{"role": "assistant", "content": response.strip()}], False,
    )
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise TokenisationError("Prompt token IDs are not an exact prefix of the full conversation.")
    completion_ids = full_ids[len(prompt_ids):]
    eot_id = _eot_id(tokenizer)
    if len(completion_ids) < 2 or completion_ids[-1] != eot_id or completion_ids.count(eot_id) != 1:
        raise TokenisationError("Assistant completion must have content and exactly one final <|eot_id|>.")
    if max_prompt_length is not None and len(prompt_ids) > max_prompt_length:
        raise SequenceTooLongError(f"Prompt has {len(prompt_ids)} tokens; limit is {max_prompt_length}.")
    if max_seq_length is not None and len(full_ids) > max_seq_length:
        raise SequenceTooLongError(f"Full sequence has {len(full_ids)} tokens; limit is {max_seq_length}.")
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": [-100] * len(prompt_ids) + completion_ids,
        "prompt_input_ids": prompt_ids,
        "completion_input_ids": completion_ids,
    }


def format_prompt_response(
    tokenizer, prompt: str, response: str, system_prompt=SYSTEM_PROMPT, max_seq_length=4096,
) -> dict:
    """Tensor wrapper retained for callers from the original pipeline."""
    import torch
    row = encode_prompt_completion(tokenizer, prompt, response, system_prompt, max_seq_length)
    return {key: torch.tensor(row[key], dtype=torch.long) for key in ("input_ids", "attention_mask", "labels")}


def format_prompt_only(tokenizer, prompt: str, system_prompt=SYSTEM_PROMPT) -> dict:
    import torch
    ids = encode_prompt(tokenizer, prompt, system_prompt)
    return {
        "input_ids": torch.tensor([ids], dtype=torch.long),
        "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
    }


def format_dpo_example(
    tokenizer, prompt: str, chosen: str, rejected: str, system_prompt=SYSTEM_PROMPT,
    max_seq_length=4096, max_prompt_length=None,
) -> dict:
    chosen_row = encode_prompt_completion(
        tokenizer, prompt, chosen, system_prompt, max_seq_length, max_prompt_length,
    )
    rejected_row = encode_prompt_completion(
        tokenizer, prompt, rejected, system_prompt, max_seq_length, max_prompt_length,
    )
    if chosen_row["prompt_input_ids"] != rejected_row["prompt_input_ids"]:
        raise TokenisationError("Chosen/rejected prompt prefixes differ.")
    return {
        "prompt_input_ids": chosen_row["prompt_input_ids"],
        "chosen_input_ids": chosen_row["completion_input_ids"],
        "rejected_input_ids": rejected_row["completion_input_ids"],
    }


def tokenizer_fingerprint(tokenizer) -> dict:
    """Capture template and vocabulary identity alongside each real run."""
    payload = json.dumps({
        "chat_template": tokenizer.chat_template,
        "vocab": tokenizer.get_vocab(),
        "special_tokens_map": tokenizer.special_tokens_map,
        "date_string": CHAT_TEMPLATE_DATE,
        "system_prompt": SYSTEM_PROMPT,
    }, sort_keys=True, ensure_ascii=False, default=str)
    return {
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "name_or_path": tokenizer.name_or_path,
        "eot_token_id": _eot_id(tokenizer),
        "render": "apply_chat_template(tokenize=False); encode(add_special_tokens=False)",
        "system_prompt": SYSTEM_PROMPT,
        "date_string": CHAT_TEMPLATE_DATE,
    }
