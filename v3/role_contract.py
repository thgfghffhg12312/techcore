#!/usr/bin/env python3
"""Canonical V3 role contract, serializer and fail-closed validation.

Scope
-----
Implements the OD-02=A role contract for 50M V3 preparation:

* training roles: only ``user`` and ``assistant``;
* strict alternation starting with ``user``;
* template: ``<|role|>{content}<|eos|>`` for every message;
* generation prompt: serialized messages + ``<|assistant|>`` (no EOS);
* literal special-token strings in content are rejected;
* ``system`` is rejected unless an explicit versioned adapter is requested
  (``techcore.system_adapter.v1``); there is no silent system->user rewrite.

This is a new versioned module; legacy scripts and v2 artifacts are not changed.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

VOCAB_SIZE = 32768
EOS_ID = 0
USER_ID = 6
ASSISTANT_ID = 7

SPECIAL_TOKENS = (
    "<|eos|>",
    "<|fim_prefix|>",
    "<|fim_suffix|>",
    "<|fim_middle|>",
    "<|think|>",
    "</|think|>",
    "<|user|>",
    "<|assistant|>",
)
ROLE_IDS = {"user": USER_ID, "assistant": ASSISTANT_ID}
ALLOWED_ROLES = ("user", "assistant")
SYSTEM_ADAPTER_V1 = "techcore.system_adapter.v1"
_LITERAL_SPECIAL_RE = re.compile(
    "|".join(re.escape(t) for t in SPECIAL_TOKENS)
)


class RoleContractError(ValueError):
    """Explicit fail-closed role/template validation error."""

    def __init__(self, code: str, message: str, *, doc_id: Any = None,
                 index: Optional[int] = None, role: Any = None,
                 adapter_version: Any = None):
        self.code = code
        self.doc_id = doc_id
        self.index = index
        self.role = role
        self.adapter_version = adapter_version
        prefix = f"[{code}]"
        if doc_id is not None:
            prefix += f" doc={doc_id!r}"
        if index is not None:
            prefix += f" message_index={index}"
        if role is not None:
            prefix += f" role={role!r}"
        super().__init__(f"{prefix}: {message}")


def _check_content(content: Any, *, doc_id: Any, index: int,
                   role: str, allow_empty_content: bool) -> str:
    if not isinstance(content, str):
        raise RoleContractError(
            "CONTENT_NOT_STRING",
            f"content must be str, got {type(content).__name__}",
            doc_id=doc_id, index=index, role=role,
        )
    if not allow_empty_content and not content.strip():
        raise RoleContractError(
            "EMPTY_CONTENT",
            "empty/whitespace-only content is rejected in V3 training data",
            doc_id=doc_id, index=index, role=role,
        )
    match = _LITERAL_SPECIAL_RE.search(content)
    if match is not None:
        raise RoleContractError(
            "LITERAL_SPECIAL_TOKEN",
            f"content contains literal special token {match.group(0)!r}; "
            "template markers must not be injected through content",
            doc_id=doc_id, index=index, role=role,
        )
    return content


def validate_messages(messages: Any, *, doc_id: Any = None,
                      allow_empty_content: bool = False) -> List[Dict[str, str]]:
    """Validate canonical training messages and return a normalized copy.

    Rules (fail-closed):
      1. non-empty list of dicts with exactly the required role/content shape
         (extra keys are rejected to catch schema drift);
      2. role in {"user", "assistant"};
      3. first role is user and roles strictly alternate;
      4. content is non-empty str (unless allow_empty_content is explicitly
         enabled) and contains no literal special-token strings.
    """
    if not isinstance(messages, list) or not messages:
        raise RoleContractError(
            "MESSAGES_NOT_NONEMPTY_LIST",
            "messages must be a non-empty list", doc_id=doc_id,
        )
    out: List[Dict[str, str]] = []
    prev_role: Optional[str] = None
    for idx, message in enumerate(messages):
        if not isinstance(message, dict):
            raise RoleContractError(
                "MESSAGE_NOT_OBJECT",
                f"message must be an object, got {type(message).__name__}",
                doc_id=doc_id, index=idx,
            )
        extra = set(message) - {"role", "content"}
        missing = {"role", "content"} - set(message)
        if missing:
            raise RoleContractError(
                "MESSAGE_MISSING_FIELDS",
                f"missing fields: {sorted(missing)}",
                doc_id=doc_id, index=idx,
            )
        if extra:
            raise RoleContractError(
                "MESSAGE_UNKNOWN_FIELDS",
                f"unknown fields: {sorted(extra)}",
                doc_id=doc_id, index=idx,
            )
        role = message.get("role")
        if role not in ALLOWED_ROLES:
            raise RoleContractError(
                "ROLE_NOT_ALLOWED",
                f"role {role!r} is not allowed under OD-02=A; allowed roles: "
                f"{ALLOWED_ROLES}",
                doc_id=doc_id, index=idx, role=role,
            )
        if idx == 0 and role != "user":
            raise RoleContractError(
                "FIRST_ROLE_MUST_BE_USER",
                f"first role must be 'user', got {role!r}",
                doc_id=doc_id, index=idx, role=role,
            )
        if prev_role == role:
            raise RoleContractError(
                "ROLES_MUST_ALTERNATE",
                f"consecutive role {role!r} is forbidden",
                doc_id=doc_id, index=idx, role=role,
            )
        content = _check_content(
            message.get("content"), doc_id=doc_id, index=idx, role=role,
            allow_empty_content=allow_empty_content,
        )
        out.append({"role": role, "content": content})
        prev_role = role
    return out


def apply_system_adapter(messages: Any, *, adapter_version: Optional[str] = None,
                         doc_id: Any = None) -> Tuple[List[Dict[str, str]], Optional[str]]:
    """Apply an explicit, versioned system adapter or fail closed.

    ``techcore.system_adapter.v1`` is the single documented rule: a leading
    ``system`` message is prepended to the first ``user`` content as
    ``system_content + "\\n\\n" + user_content``.  The adapter is opt-in; without
    the exact version string any ``system`` role is an error.  The returned
    second value is the adapter version actually applied (or None).
    """
    if not isinstance(messages, list) or not messages:
        raise RoleContractError(
            "MESSAGES_NOT_NONEMPTY_LIST", "messages must be a non-empty list",
            doc_id=doc_id,
        )
    roles = [m.get("role") if isinstance(m, dict) else None for m in messages]
    if "system" not in roles:
        return validate_messages(messages, doc_id=doc_id), None
    if adapter_version != SYSTEM_ADAPTER_V1:
        raise RoleContractError(
            "SYSTEM_REQUIRES_EXPLICIT_ADAPTER",
            "role 'system' is not allowed without explicit "
            f"adapter_version={SYSTEM_ADAPTER_V1!r}; no silent system->user rewrite",
            doc_id=doc_id, role="system", adapter_version=adapter_version,
        )
    if roles.count("system") != 1 or roles[0] != "system":
        raise RoleContractError(
            "SYSTEM_ADAPTER_POSITION",
            "techcore.system_adapter.v1 supports exactly one leading system message",
            doc_id=doc_id, role="system", adapter_version=adapter_version,
        )
    if len(messages) < 2 or not isinstance(messages[1], dict) or messages[1].get("role") != "user":
        raise RoleContractError(
            "SYSTEM_ADAPTER_NEEDS_USER",
            "techcore.system_adapter.v1 requires a user message after system",
            doc_id=doc_id, index=1, role="system",
            adapter_version=adapter_version,
        )
    system_msg = messages[0]
    if set(system_msg) - {"role", "content"} or "content" not in system_msg:
        raise RoleContractError(
            "MESSAGE_FIELDS_INVALID",
            "system message must contain only role and content",
            doc_id=doc_id, index=0, role="system",
        )
    if not isinstance(system_msg.get("content"), str):
        raise RoleContractError(
            "CONTENT_NOT_STRING", "system content must be str",
            doc_id=doc_id, index=0, role="system",
        )
    sys_content = _check_content(
        system_msg.get("content"), doc_id=doc_id, index=0, role="system",
        allow_empty_content=False,
    )
    # Validate the remainder first; this also rejects literal special tokens.
    rest = validate_messages(messages[1:], doc_id=doc_id)
    first_user = dict(rest[0])
    first_user["content"] = sys_content + "\n\n" + first_user["content"]
    # Re-check after concatenation so no literal token is introduced.
    _check_content(first_user["content"], doc_id=doc_id, index=1, role="user",
                   allow_empty_content=False)
    rest[0] = first_user
    return rest, SYSTEM_ADAPTER_V1


def serialize_messages(messages: Sequence[Dict[str, str]], tokenizer: Any, *,
                       add_generation_prompt: bool = False,
                       adapter_version: Optional[str] = None,
                       doc_id: Any = None,
                       require_assistant_ending: bool = False) -> Dict[str, Any]:
    """Serialize messages to canonical token ids + loss mask.

    Returns a dict with ``token_ids``, ``mask`` (1 only for assistant content
    and trailing assistant EOS), ``segments`` with role/start/end/eos positions,
    ``system_adapter`` version, and ``ends_with_assistant`` flag.

    ``add_generation_prompt=True`` appends ``<|assistant|>`` with mask 0 and
    expects the last serialized message to be ``user`` (generation prompt).
    """
    normalized, applied = apply_system_adapter(
        list(messages), adapter_version=adapter_version, doc_id=doc_id,
    )
    if require_assistant_ending and normalized[-1]["role"] != "assistant":
        raise RoleContractError(
            "LAST_ROLE_MUST_BE_ASSISTANT",
            "training sequence must end with an assistant turn",
            doc_id=doc_id, role=normalized[-1]["role"],
        )
    if add_generation_prompt and normalized[-1]["role"] != "user":
        raise RoleContractError(
            "GENERATION_PROMPT_NEEDS_USER_LAST",
            "generation prompt requires last message role 'user'",
            doc_id=doc_id, role=normalized[-1]["role"],
        )

    eos_id = tokenizer.token_to_id("<|eos|>")
    user_id = tokenizer.token_to_id("<|user|>")
    asst_id = tokenizer.token_to_id("<|assistant|>")
    if (eos_id, user_id, asst_id) != (EOS_ID, USER_ID, ASSISTANT_ID):
        raise RoleContractError(
            "TOKENIZER_SPECIAL_IDS_MISMATCH",
            f"expected eos/user/assistant ids {(EOS_ID, USER_ID, ASSISTANT_ID)}, "
            f"got {(eos_id, user_id, asst_id)}",
            doc_id=doc_id,
        )

    token_ids: List[int] = []
    mask: List[int] = []
    segments: List[Dict[str, Any]] = []
    for idx, message in enumerate(normalized):
        role = message["role"]
        role_id = ROLE_IDS[role]
        content_ids = list(tokenizer.encode(message["content"], add_special_tokens=False).ids)
        start = len(token_ids)
        token_ids.append(role_id)
        mask.append(0)
        content_start = len(token_ids)
        token_ids.extend(content_ids)
        mask.extend([1 if role == "assistant" else 0] * len(content_ids))
        content_end = len(token_ids)
        token_ids.append(EOS_ID)
        mask.append(1 if role == "assistant" else 0)
        eos_pos = len(token_ids) - 1
        segments.append({
            "message_index": idx,
            "role": role,
            "role_token": role_id,
            "content_start": content_start,
            "content_end": content_end,
            "eos_pos": eos_pos,
        })

    generation_marker_pos = None
    if add_generation_prompt:
        generation_marker_pos = len(token_ids)
        token_ids.append(ASSISTANT_ID)
        mask.append(0)

    if not token_ids or len(token_ids) != len(mask):
        raise RoleContractError("INTERNAL_LENGTH_MISMATCH", "tokens/mask length mismatch")
    if any((not isinstance(t, int)) or t < 0 or t >= VOCAB_SIZE for t in token_ids):
        raise RoleContractError("TOKEN_ID_OUT_OF_RANGE", f"token id outside [0,{VOCAB_SIZE})")
    return {
        "token_ids": token_ids,
        "mask": mask,
        "segments": segments,
        "system_adapter": applied,
        "ends_with_assistant": normalized[-1]["role"] == "assistant",
        "generation_marker_pos": generation_marker_pos,
        "n_messages": len(normalized),
    }
