from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_DEFAULT_MIN_CONFIDENCE = 0.7

_QUESTION_MARKERS = (
    "phải không",
    "có phải",
    "không nhỉ",
    "là gì",
    "tên gì",
    "ở đâu",
    "làm nghề gì",
    "con gì",
    "như thế nào",
    "bạn có biết",
    "bạn biết",
    "bạn có thể nhắc lại",
    "nhắc lại giúp",
    "nhắc lại style",
    "bạn thử nhớ lại",
    "đâu mới là",
    "mình còn ở",
    "mình có sống ở",
)

_NEGATION_OR_NOISE_MARKERS = (
    "không còn",
    "không phải",
    "không sống ở",
    "chỉ là câu đùa",
    "câu đùa",
    "đùa với",
    "nói đùa",
    "chỉ là nơi",
    "đi họp",
    "bay ra họp",
    "đi công tác",
    "đừng nói",
    "đừng lấy",
    "thông tin cũ",
    "ví dụ cũ",
    "lúc đầu mình nói",
    "trước đó có nhắc",
    "nếu sau này mình có nhắc",
    "nếu ai đó nhắc",
    "hay là chuyển sang",
)

_HEDGING_MARKERS = (
    "có thể",
    "có lẽ",
    "hình như",
    "chắc là",
    "biết đâu",
    "đang cân nhắc",
    "có khi",
    "tạm đoán",
    "nghe đồn",
)

_TECH_KEYWORDS = (
    ("Python", ("python", "async python")),
    ("AI ứng dụng", ("ai ứng dụng",)),
    ("AI agent", ("ai agent", "agent")),
    ("AI", ("ai",)),
    ("MLOps", ("mlops",)),
    ("RAG", ("rag",)),
    ("benchmark memory", ("benchmark memory",)),
    ("evaluation", ("evaluation",)),
)

_STYLE_PHRASES = (
    ("3 bullet", ("3 bullet", "ba bullet")),
    ("ngắn gọn", ("ngắn gọn", "bullet ngắn", "câu trả lời gọn", "câu trả lời ngắn", "gọn, có cấu trúc")),
    ("rõ ý", ("rõ ý",)),
    ("có cấu trúc", ("có cấu trúc",)),
    ("có bullet", ("có bullet", "thành bullet")),
    ("có ví dụ thực chiến", ("ví dụ thực chiến",)),
    ("có ví dụ thực tế", ("ví dụ thực tế",)),
    ("ưu tiên so sánh trade-off", ("trade-off",)),
)

_NON_PROFESSION_PREFIXES = (
    "việc",
    "sạch",
    "bài",
    "demo",
    "test",
    "được",
    "gì",
    "lại",
    "rõ",
    "hơn",
    "tốt",
    "sai",
    "đúng",
    "nhanh",
    "chậm",
    "nghiệp",
    "mới",
    "cũ",
    "hiện",
)


def estimate_tokens(text: str) -> int:
    """Simple deterministic token estimator shared across all agents and benchmarks.

    - Returns 0 for empty or whitespace-only text.
    - Approximates tokens as ceil(len(stripped) / 4), returning a positive int for non-empty text.
    """

    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent markdown storage for per-user `User.md` profiles."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        raw = (user_id or "").strip()
        if not raw or raw in {".", ".."}:
            raise ValueError(f"Invalid user_id: {user_id!r}")
        if any(sep in raw for sep in ("/", "\\", ":", "\x00")) or ".." in raw:
            raise ValueError(f"Unsafe path characters in user_id: {user_id!r}")

        if re.fullmatch(r"[A-Za-z0-9._-]+", raw):
            safe_folder = raw
        else:
            slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-") or "user"
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
            safe_folder = f"{slug}_{digest}"

        root_resolved = self.root_dir.resolve()
        target = (self.root_dir / safe_folder / "User.md")
        if not target.resolve().is_relative_to(root_resolved):
            raise ValueError(f"Resolved profile path escapes root_dir: {user_id!r}")
        return target

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        path = self.path_for(user_id)
        if not path.exists():
            return False
        current = path.read_text(encoding="utf-8")
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        path.write_text(updated, encoding="utf-8")
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def facts(self, user_id: str) -> dict[str, str]:
        """Parse structured `- key: value` lines from `User.md`."""

        text = self.read_text(user_id)
        parsed: dict[str, str] = {}
        for line in text.splitlines():
            match = re.match(r"^\s*-\s*([a-zA-Z0-9_]+)\s*:\s*(.+?)\s*$", line)
            if match:
                key, value = match.group(1).strip(), match.group(2).strip()
                if value:
                    parsed[key] = value
        return parsed

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path:
        """Persist fact updates into `User.md`, editing existing lines in place when present."""

        if not updates:
            return self.path_for(user_id)

        current = self.read_text(user_id)
        existing = self.facts(user_id)

        if not current.strip():
            lines = ["# User Profile", ""]
            merged = dict(existing)
            merged.update(updates)
            for key in PROFILE_FIELDS:
                if key in merged:
                    lines.append(f"- {key}: {merged[key]}")
            for key, value in merged.items():
                if key not in PROFILE_FIELDS:
                    lines.append(f"- {key}: {value}")
            return self.write_text(user_id, "\n".join(lines) + "\n")

        for key, new_value in updates.items():
            new_line = f"- {key}: {new_value}"
            if key in existing:
                old_line = f"- {key}: {existing[key]}"
                if old_line != new_line:
                    self.edit_text(user_id, old_line, new_line)
            else:
                text = self.read_text(user_id)
                if text and not text.endswith("\n"):
                    text += "\n"
                self.write_text(user_id, text + new_line + "\n")
        return self.path_for(user_id)


def _is_question_sentence(sentence: str) -> bool:
    norm = normalize_text(sentence)
    lower = norm.casefold()
    if norm.endswith("?"):
        return True
    if any(marker in lower for marker in _QUESTION_MARKERS):
        return True
    return False


def _is_negated_or_noise_clause(clause: str) -> bool:
    lower = normalize_text(clause).casefold()
    return any(marker in lower for marker in _NEGATION_OR_NOISE_MARKERS)


def _clause_confidence(clause: str, base: float = 0.9) -> float:
    lower = normalize_text(clause).casefold()
    if any(marker in lower for marker in _HEDGING_MARKERS):
        return min(base, 0.4)
    return base


def _split_clauses(sentence: str) -> list[str]:
    parts = re.split(r"[,;:]|\b(?:chứ|nhưng|dù|tuy nhiên)\b", sentence, flags=re.IGNORECASE)
    return [normalize_text(p) for p in parts if normalize_text(p)]


def _clean_extracted_value(value: str, stop_patterns: tuple[str, ...] = ()) -> str:
    cleaned = normalize_text(value).strip(" .!?,;:\"'")
    for pat in stop_patterns:
        cleaned = re.split(pat, cleaned, maxsplit=1, flags=re.IGNORECASE)[0].strip(" .!?,;:\"'")
    return cleaned


def _extract_name(clause: str) -> str | None:
    lower = clause.casefold()
    if any(pet_word in lower for pet_word in ("corgi", "chó", "mèo", "thú cưng", "con ", "bé ")):
        if "mình tên" not in lower and "tôi tên" not in lower and "tên mình" not in lower:
            return None

    patterns = (
        r"(?:mình|tôi|em|anh|chị)\s+tên\s+(?:là\s+)?([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9_-]*(?:\s+[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9_-]*){0,3})",
        r"tên\s+(?:mình|tôi)\s+là\s+([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9_-]*(?:\s+[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9_-]*){0,3})",
        r"^tên\s+([A-ZÀ-Ỹ][A-Za-zÀ-ỹ0-9_-]*(?:\s+[A-ZÀ-Ỹ][A-Za-zÀ-ỹ0-9_-]*){0,3})$",
    )
    for pat in patterns:
        match = re.search(pat, clause, flags=re.IGNORECASE)
        if match:
            candidate = _clean_extracted_value(
                match.group(1),
                stop_patterns=(r"\b(?:và|hiện|đang|ở|làm|nghề|thích)\b",),
            )
            if candidate and candidate.casefold() not in {"gì", "nào", "ai", "là"}:
                return candidate
    return None


def _extract_location(clause: str) -> str | None:
    lower = clause.casefold()
    # Explicit transition pattern: "từ <old> sang <new>"
    transition = re.search(r"(?:chuyển|cập nhật|đổi).*?\bsang\b(.*)$", clause, flags=re.IGNORECASE)
    if transition:
        locs = find_known_locations(transition.group(1))
        if locs:
            return locs[0][0]

    location_cues = (
        "đang sống ở",
        "sống ở",
        "đang ở",
        "hiện ở",
        "hiện tại ở",
        "nơi ở hiện tại là",
        "nơi ở là",
        "mình ở",
        "tôi ở",
        "vẫn ở",
        "đang làm việc ở",
        "chuyển sang sống ở",
        "chuyển về",
        "chuyển tới",
        "chuyển đến",
    )
    if not any(cue in lower for cue in location_cues):
        return None

    locs = find_known_locations(clause)
    if locs:
        return locs[0][0]

    # Fallback for unseen capitalized place names not in KNOWN_LOCATIONS
    fallback = re.search(
        r"(?:đang sống ở|sống ở|đang ở|hiện ở|nơi ở hiện tại là|chuyển sang sống ở)\s+([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,2})",
        clause,
    )
    if fallback:
        return _clean_extracted_value(fallback.group(1))
    return None


def _extract_profession(clause: str) -> str | None:
    patterns = (
        r"(?:chuyển sang|đổi sang)\s+(?:làm\s+)?([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9\s/-]{1,40})",
        r"nghề(?:\s+nghiệp)?(?:\s+hiện\s+tại)?(?:\s+của\s+mình)?(?:\s+vẫn)?\s+là\s+([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9\s/-]{1,40})",
        r"(?:đang làm|mình làm|tôi làm|và làm|làm nghề)\s+([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9\s/-]{1,40})",
        r"^nghề\s+([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9\s/-]{1,40})",
    )
    for pat in patterns:
        match = re.search(pat, clause, flags=re.IGNORECASE)
        if not match:
            continue
        candidate = _clean_extracted_value(
            match.group(1),
            stop_patterns=(
                r"\b(?:cho|ở|với|tại|nữa|nhé|nha|vì|để|không đổi|nên|và)\b",
            ),
        )
        if not candidate:
            continue
        first_word = candidate.split()[0].casefold()
        if first_word in _NON_PROFESSION_PREFIXES:
            continue
        # Avoid mistaking a location after "chuyển sang" for a profession
        if find_known_locations(candidate) and len(candidate.split()) <= 3:
            continue
        if candidate.casefold() in {"gì", "nào", "đó", "này", "mới", "cũ"}:
            continue
        return candidate
    return None


def _extract_response_style(clause: str) -> str | None:
    lower = clause.casefold()
    style_triggers = (
        "trả lời",
        "style",
        "giải thích",
        "trình bày",
        "bullet",
        "ngắn gọn",
        "ví dụ thực tế",
        "ví dụ thực chiến",
    )
    if not any(t in lower for t in style_triggers):
        return None
    found: list[str] = []
    for canonical, aliases in _STYLE_PHRASES:
        if any(alias in lower for alias in aliases):
            if canonical not in found:
                found.append(canonical)
    if not found:
        return None
    return ", ".join(found)


def _extract_interests(clause: str) -> str | None:
    lower = clause.casefold()
    if not any(cue in lower for cue in ("thích", "quan tâm", "học thêm về", "đọc về", "liên quan nhiều tới")):
        return None
    found: list[str] = []
    for canonical, aliases in _TECH_KEYWORDS:
        for alias in aliases:
            if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", lower):
                if canonical not in found:
                    found.append(canonical)
                break
    # Keep "AI" covered if "AI ứng dụng" or "AI agent" already present
    if "AI" in found and ("AI ứng dụng" in found or "AI agent" in found):
        found.remove("AI")
    if not found:
        return None
    return ", ".join(found)


def _extract_favorite_drink(clause: str) -> str | None:
    patterns = (
        r"đồ uống yêu thích(?:\s+của\s+mình)?\s+là\s+([^.,;!?]+)",
        r"(?:vẫn uống|thích uống)\s+([^.,;!?]+)",
    )
    for pat in patterns:
        match = re.search(pat, clause, flags=re.IGNORECASE)
        if match:
            candidate = _clean_extracted_value(
                match.group(1),
                stop_patterns=(r"\b(?:như cũ|nhưng|vì|để|mỗi ngày)\b",),
            )
            if candidate and candidate.casefold() not in {"gì", "nào"}:
                return candidate
    return None


def _extract_favorite_food(clause: str) -> str | None:
    patterns = (
        r"món ăn yêu thích(?:\s+của\s+mình)?\s+là\s+([^.,;!?]+)",
        r"món ruột(?:\s+của\s+mình)?\s+là\s+([^.,;!?]+)",
        r"ăn\s+([^.,;!?]+?)\s+và thấy đúng là món ruột",
    )
    for pat in patterns:
        match = re.search(pat, clause, flags=re.IGNORECASE)
        if match:
            candidate = _clean_extracted_value(
                match.group(1),
                stop_patterns=(r"\b(?:nhưng|vì|và)\b",),
            )
            if candidate and candidate.casefold() not in {"gì", "nào"}:
                return candidate
    return None


def _extract_pet(clause: str) -> str | None:
    match = re.search(
        r"(?:mình|tôi)\s+nuôi\s+(?:một\s+)?(?:bé\s+|con\s+)?([^.,;!?]+)",
        clause,
        flags=re.IGNORECASE,
    )
    if match:
        candidate = _clean_extracted_value(
            match.group(1),
            stop_patterns=(r"\b(?:vì|và|nhưng|để)\b",),
        )
        if candidate and candidate.casefold() not in {"gì", "con gì"}:
            return candidate
    return None


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract stable profile facts together with heuristic confidence scores in [0.0, 1.0].

    Used directly by AdvancedAgent when applying `config.confidence_threshold` (Bonus B1).
    """

    updates: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message):
        if _is_question_sentence(sentence):
            continue

        # Handle whole-sentence noise like "Hà Nội chỉ là nơi đi họp, mình không sống ở đó."
        clauses = _split_clauses(sentence)
        for clause in clauses:
            if _is_negated_or_noise_clause(clause):
                continue

            conf = _clause_confidence(clause, base=0.92)

            name = _extract_name(clause)
            if name:
                updates["name"] = (name, conf)

            location = _extract_location(clause)
            if location:
                updates["location"] = (location, conf)

            profession = _extract_profession(clause)
            if profession:
                updates["profession"] = (profession, conf)

            style = _extract_response_style(clause)
            if style:
                prev_style = updates.get("response_style", ("", 0.0))[0]
                merged_style = _merge_comma_values(prev_style, style)
                updates["response_style"] = (merged_style, conf)

            interests = _extract_interests(clause)
            if interests:
                prev_int = updates.get("interests", ("", 0.0))[0]
                merged_int = _merge_comma_values(prev_int, interests)
                updates["interests"] = (merged_int, conf)

            drink = _extract_favorite_drink(clause)
            if drink:
                updates["favorite_drink"] = (drink, conf)

            food = _extract_favorite_food(clause)
            if food:
                updates["favorite_food"] = (food, conf)

            pet = _extract_pet(clause)
            if pet:
                updates["pet"] = (pet, conf)

    return updates


def _merge_comma_values(existing: str, incoming: str) -> str:
    items: list[str] = []
    seen: set[str] = set()
    for chunk in (existing, incoming):
        for raw in chunk.split(","):
            val = normalize_text(raw)
            if not val:
                continue
            key = val.casefold()
            if key not in seen:
                seen.add(key)
                items.append(val)
    return ", ".join(items)


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts, ignoring questions, noise, and low-confidence guesses."""

    scored = extract_profile_updates_with_confidence(message)
    return {key: value for key, (value, conf) in scored.items() if conf >= _DEFAULT_MIN_CONFIDENCE}


def _compact_snippet(text: str, max_chars: int = 80) -> str:
    norm = normalize_text(text)
    if len(norm) <= max_chars:
        return norm
    first_sentence = split_sentences(norm)[0] if split_sentences(norm) else norm
    if len(first_sentence) <= max_chars:
        return first_sentence
    return first_sentence[: max_chars - 1].rstrip() + "…"


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages while preserving stable user facts."""

    fact_items: list[str] = []
    context_items: list[str] = []
    seen: set[str] = set()

    for msg in messages:
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue
        role = str(msg.get("role", "user"))

        # Preserve any extracted stable facts explicitly
        extracted = extract_profile_updates(content)
        if extracted:
            fact_str = "; ".join(f"{k}={v}" for k, v in extracted.items())
            key = fact_str.casefold()
            if key not in seen:
                seen.add(key)
                fact_items.append(fact_str)
            continue

        snippet = _compact_snippet(content, max_chars=75)
        if role == "summary":
            # Existing summary entries separated by " | "
            for part in content.split(" | "):
                part = normalize_text(part)
                if not part:
                    continue
                key = part.casefold()
                if key not in seen:
                    seen.add(key)
                    if "=" in part or extract_profile_updates(part):
                        fact_items.append(part)
                    else:
                        context_items.append(_compact_snippet(part, max_chars=75))
            continue

        key = snippet.casefold()
        if key not in seen:
            seen.add(key)
            context_items.append(snippet)

    # Always keep fact items first, then fill remaining slots with most recent context items
    remaining_slots = max(1, max_items - len(fact_items))
    selected = fact_items[:max_items] + context_items[-remaining_slots:]
    return " | ".join(selected[:max_items])


@dataclass
class CompactMemoryManager:
    """Compact memory manager for long threads: keeps recent messages full and summarizes older turns."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        entry = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        summary_text = str(entry["summary"])
        total_tokens = estimate_tokens(summary_text) + sum(
            estimate_tokens(m["content"]) for m in messages
        )

        keep = max(0, self.keep_messages)
        if total_tokens > self.threshold_tokens and len(messages) > keep:
            older = messages[:-keep] if keep > 0 else list(messages)
            recent = messages[-keep:] if keep > 0 else []

            to_summarize: list[dict[str, str]] = []
            if summary_text.strip():
                to_summarize.append({"role": "summary", "content": summary_text})
            to_summarize.extend(older)

            entry["summary"] = summarize_messages(to_summarize, max_items=6)
            entry["messages"] = recent
            entry["compactions"] = int(entry["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        return self.state[thread_id]

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])  # type: ignore[arg-type]


@dataclass
class DecayRecord:
    """Tracks recency and reinforcement count for a stored profile fact (Bonus B2)."""

    value: str
    last_turn: int
    reinforcements: int = 1


@dataclass
class MemoryDecayPolicy:
    """Deterministic exponential memory decay with reinforcement bonus (Bonus B2).

    strength(t) = min(1.0, (1.0 + 0.15 * (reinforcements - 1)) * exp(-decay_rate * age))
    where age = max(0, current_turn - last_turn).
    """

    decay_rate: float = 0.08
    min_strength: float = 0.35
    records: dict[str, dict[str, DecayRecord]] = field(default_factory=dict)

    def touch(self, user_id: str, key: str, value: str, current_turn: int) -> None:
        user_recs = self.records.setdefault(user_id, {})
        existing = user_recs.get(key)
        if existing and existing.value.casefold() == value.casefold():
            existing.last_turn = current_turn
            existing.reinforcements += 1
        else:
            user_recs[key] = DecayRecord(value=value, last_turn=current_turn, reinforcements=1)

    def strength(self, user_id: str, key: str, current_turn: int) -> float:
        rec = self.records.get(user_id, {}).get(key)
        if rec is None:
            return 0.0
        age = max(0, current_turn - rec.last_turn)
        boost = 1.0 + 0.15 * (rec.reinforcements - 1)
        return min(1.0, boost * math.exp(-self.decay_rate * age))

    def active_facts(self, user_id: str, current_turn: int) -> dict[str, str]:
        user_recs = self.records.get(user_id, {})
        return {
            key: rec.value
            for key, rec in user_recs.items()
            if self.strength(user_id, key, current_turn) >= self.min_strength
        }

    def stale_keys(self, user_id: str, current_turn: int) -> list[str]:
        user_recs = self.records.get(user_id, {})
        return [
            key
            for key in user_recs
            if self.strength(user_id, key, current_turn) < self.min_strength
        ]
