from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


def _requested_fields(question: str) -> list[str]:
    lower = normalize_text(question).casefold()
    requested: list[str] = []

    field_cues = (
        ("name", ("tên", "là ai")),
        ("location", ("ở đâu", "nơi ở", "còn ở", "sống ở", "đang sống", "nơi mình")),
        ("profession", ("nghề", "công việc", "làm gì")),
        ("response_style", ("style", "kiểu trả lời", "trả lời như thế nào")),
        ("interests", ("mối quan tâm", "quan tâm", "kỹ thuật")),
        ("favorite_drink", ("đồ uống", "uống")),
        ("favorite_food", ("món ăn", "ăn yêu thích")),
        ("pet", ("nuôi", "thú cưng", "con gì")),
    )
    for key, cues in field_cues:
        if any(cue in lower for cue in cues):
            requested.append(key)

    if not requested and any(cue in lower for cue in ("tóm tắt", "mô tả", "nhắc lại")):
        requested = list(PROFILE_FIELDS.keys())
    return requested


def _is_recall_prompt(message: str) -> bool:
    norm = normalize_text(message)
    lower = norm.casefold()
    if norm.endswith("?"):
        return True
    triggers = (
        "nhắc lại",
        "tóm tắt",
        "mô tả",
        "tên gì",
        "ở đâu",
        "nghề gì",
        "là gì",
        "con gì",
        "đâu mới là",
        "bạn có biết",
        "bạn biết",
        "bạn thử nhớ",
    )
    return any(t in lower for t in triggers)


class BaselineAgent:
    """Agent A (Baseline): within-session memory only, no persistent `User.md`, no compaction."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting (deterministic offline path)."""

        del user_id  # Baseline does not share memory across threads via user_id.
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        del thread_id
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        del user_id
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Prompt context includes full thread history plus the current user message once.
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        response_text = self._generate_within_session_reply(session.messages, message)
        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _generate_within_session_reply(self, messages: list[dict[str, str]], current_message: str) -> str:
        # Collect facts strictly from messages inside THIS thread only.
        thread_facts: dict[str, str] = {}
        for msg in messages:
            if msg["role"] != "user":
                continue
            updates = extract_profile_updates(msg["content"])
            thread_facts.update(updates)

        if _is_recall_prompt(current_message):
            requested = _requested_fields(current_message)
            answers: list[str] = []
            for key in requested:
                if key in thread_facts:
                    answers.append(f"{PROFILE_FIELDS.get(key, key)}: {thread_facts[key]}")
            if answers:
                return "Trong phiên hiện tại mình nhớ: " + "; ".join(answers) + "."
            return "Mình không có thông tin này trong phiên hiện tại."

        return "Đã ghi nhận thông tin trong phiên này."

    def _maybe_build_langchain_agent(self):
        """Optional live mode helper (not required for offline core)."""

        return build_chat_model(self.config.model)
