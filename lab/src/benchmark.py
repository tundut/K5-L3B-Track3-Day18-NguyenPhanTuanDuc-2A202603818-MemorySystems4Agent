from __future__ import annotations

import dataclasses
import json
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 1.0 if all expected substrings appear, 0.5 if partial, 0.0 if none or empty expected."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight deterministic quality heuristic in [0.0, 5.0] for offline mode.

    Formula:
    - 0.0 if answer is empty
    - 3.5 * recall_points(answer, expected)  (fact coverage)
    - +0.5 if len(answer.strip()) >= 12       (informative non-trivial length)
    - +0.5 if not a generic unknown refusal   (actionable answer)
    - +0.5 if concise (<= 350 chars) and structured (contains ':', '-', or '.')
    Clamped to [0.0, 5.0].
    """

    cleaned = (answer or "").strip()
    if not cleaned:
        return 0.0

    score = 3.5 * recall_points(cleaned, expected)
    if len(cleaned) >= 12:
        score += 0.5

    lower = _norm(cleaned)
    refusals = ("không có thông tin", "chưa có thông tin", "không biết")
    if not any(r in lower for r in refusals):
        score += 0.5

    if len(cleaned) <= 350 and any(ch in cleaned for ch in (":", "-", ".")):
        score += 0.5

    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over a list of conversations using the unified benchmark protocol."""

    del config  # Agent is already configured by the caller with isolated suite state.
    unique_users = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    initial_memory = sum(agent.memory_file_size(uid) for uid in unique_users)

    used_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = conv["user_id"]
        conv_id = conv.get("id", f"conv-{conv_idx}")
        train_thread = f"{conv_id}::train"
        used_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}::recall::{q_idx}"
            used_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, item["question"])
            answer = str(result.get("response", ""))
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(tid) for tid in used_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(tid) for tid in used_threads)
    compactions = sum(agent.compaction_count(tid) for tid in used_threads)
    final_memory = sum(agent.memory_file_size(uid) for uid in unique_users)
    memory_growth_bytes = final_memory - initial_memory

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub-flavored markdown table."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github")


def _run_suite(title: str, dataset_path: Path, base_config) -> str:
    conversations = load_conversations(dataset_path)
    with tempfile.TemporaryDirectory(prefix="day18_bench_") as tmp_dir:
        suite_config = dataclasses.replace(base_config, state_dir=Path(tmp_dir))
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)
        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, suite_config),
            run_agent_benchmark("Advanced", advanced, conversations, suite_config),
        ]
    turns_count = sum(len(c.get("turns", [])) for c in conversations)
    recall_count = sum(len(c.get("recall_questions", [])) for c in conversations)
    conv_label = "conversation" if len(conversations) == 1 else "conversations"
    header = f"## {title} ({len(conversations)} {conv_label}, {turns_count} turns, {recall_count} recall questions)"
    return f"{header}\n\n{format_rows(rows)}"


def main() -> None:
    """Run both Standard and Long-Context Stress benchmark suites with clean temporary state."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard_table = _run_suite(
        "Standard Benchmark",
        root / "lab/raw-data/conversations.json",
        config,
    )
    stress_table = _run_suite(
        "Long-Context Stress Benchmark",
        root / "lab/raw-data/advanced_long_context.json",
        config,
    )

    print(standard_table)
    print()
    print(stress_table)


if __name__ == "__main__":
    main()
