from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    _merge_comma_values,
    estimate_tokens,
    extract_profile_updates_with_confidence,
)
from model_provider import build_chat_model
from vi_text import normalize_text

_MERGEABLE_FIELDS = {"interests", "response_style"}


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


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


class AdvancedAgent:
    """Agent B (Advanced): within-session memory + persistent `User.md` + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_scopes: dict[str, set[str]] = {}
        self.langchain_agent = None

    def _scope(self, user_id: str, thread_id: str) -> str:
        scoped = f"{user_id}::{thread_id}"
        self._thread_scopes.setdefault(thread_id, set()).add(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and optional live mode."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scopes = self._thread_scopes.get(thread_id, set())
        if not scopes:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(s) for s in scopes)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # 1. Extract stable facts with confidence filtering (Bonus B1).
        scored = extract_profile_updates_with_confidence(message)
        filtered = {
            key: value
            for key, (value, conf) in scored.items()
            if conf >= self.config.confidence_threshold
        }

        # 2. Persist updates into User.md (overwrite corrections, merge multi-value preferences).
        if filtered:
            existing = self.profile_store.facts(user_id)
            to_save: dict[str, str] = {}
            for key, value in filtered.items():
                if key in _MERGEABLE_FIELDS and key in existing:
                    to_save[key] = _merge_comma_values(existing[key], value)
                else:
                    to_save[key] = value
            self.profile_store.upsert_facts(user_id, to_save)

        # 3. Append user message into user-scoped compact memory.
        scoped = self._scope(user_id, thread_id)
        self.compact_memory.append(scoped, "user", message)

        # 4. Measure prompt context load: User.md + summary + recent kept messages (incl. current message once).
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Generate deterministic response from persisted profile + compact context.
        response_text = self._offline_response(user_id, thread_id, message)

        # 6. Append assistant reply and update token accounting.
        self.compact_memory.append(scoped, "assistant", response_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(response_text)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile_text = self.profile_store.read_text(user_id)
        scoped = self._scope(user_id, thread_id)
        ctx = self.compact_memory.context(scoped)
        summary_text = str(ctx.get("summary", ""))
        recent_messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]
        return (
            estimate_tokens(profile_text)
            + estimate_tokens(summary_text)
            + sum(estimate_tokens(m["content"]) for m in recent_messages)
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        facts = self.profile_store.facts(user_id)
        scoped = self._scope(user_id, thread_id)
        ctx = self.compact_memory.context(scoped)

        if _is_recall_prompt(message):
            requested = _requested_fields(message)
            parts: list[str] = []
            for key in requested:
                if key in facts:
                    parts.append(f"{PROFILE_FIELDS.get(key, key)}: {facts[key]}")
            if not parts and facts:
                for key in PROFILE_FIELDS:
                    if key in facts:
                        parts.append(f"{PROFILE_FIELDS[key]}: {facts[key]}")
            if parts:
                style = facts.get("response_style", "")
                if "3 bullet" in style.casefold():
                    bullets = [f"- {item}" for item in parts[:3]]
                    if len(parts) > 3:
                        bullets[-1] += "; " + "; ".join(parts[3:])
                    return "Theo hồ sơ đã lưu:\n" + "\n".join(bullets)
                return "Theo hồ sơ đã lưu: " + "; ".join(parts) + "."

            summary_text = str(ctx.get("summary", "")).strip()
            if summary_text:
                return f"Tóm tắt gần đây: {summary_text}"
            return "Mình chưa có thông tin này trong hồ sơ."

        return "Đã cập nhật và ghi nhớ thông tin."

    def _maybe_build_langchain_agent(self):
        """Optional live mode helper (not required for offline core)."""

        return build_chat_model(self.config.model)
