from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import MemoryDecayPolicy, UserProfileStore


def make_config(tmp_path: Path):
    """Build an isolated config for student tests with a low compaction threshold."""

    base = load_config(Path(__file__).resolve().parents[3])
    return dataclasses.replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, read, edited once, isolated per user, and rejects unsafe paths."""

    store = UserProfileStore(tmp_path / "profiles")

    # Non-existent profile starts empty with 0 bytes
    assert store.read_text("sv_alpha") == ""
    assert store.file_size("sv_alpha") == 0

    # Create and read back
    written_path = store.write_text("sv_alpha", "# User Profile\n\n- location: Cần Thơ\n- note: Cần Thơ\n")
    assert written_path.exists()
    assert written_path == store.path_for("sv_alpha")
    assert store.file_size("sv_alpha") > 0
    assert "Cần Thơ" in store.read_text("sv_alpha")

    # Edit replaces exactly one occurrence; missing target returns False
    assert store.edit_text("sv_alpha", "Cần Thơ", "Đà Lạt") is True
    content = store.read_text("sv_alpha")
    assert "- location: Đà Lạt" in content
    assert "- note: Cần Thơ" in content
    assert store.edit_text("sv_alpha", "không có trong file", "X") is False

    # User isolation
    store.write_text("sv_beta", "# User Profile\n\n- location: Hải Phòng\n")
    assert "Đà Lạt" not in store.read_text("sv_beta")
    assert "Hải Phòng" not in store.read_text("sv_alpha")

    # Path traversal protection
    with pytest.raises(ValueError):
        store.path_for("../../etc/passwd")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent messages and earlier facts."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("sv_long", "thread_compact", "Mình tên là Minh Quân. Mình đang sống ở Quy Nhơn.")
    for i in range(10):
        long_turn = f"Bối cảnh dự án phần mềm phân tán số {i}: " + ("chi tiết kiến trúc hệ thống " * 14)
        agent.reply("sv_long", "thread_compact", long_turn)

    assert agent.compaction_count("thread_compact") >= 2
    scoped = "sv_long::thread_compact"
    ctx = agent.compact_memory.context(scoped)
    assert isinstance(ctx["summary"], str) and len(ctx["summary"].strip()) > 0
    assert len(ctx["messages"]) <= cfg.compact_keep_messages
    assert "minh quân" in ctx["summary"].casefold()

    # Independent thread is unaffected
    agent.reply("sv_long", "thread_short", "Xin chào ngắn gọn.")
    assert agent.compaction_count("thread_short") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across new thread and restart while Baseline forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    intro = "Mình tên là Bảo Ngọc. Mình đang sống ở Đà Lạt và làm data engineer. Đồ uống yêu thích là trà ô long."
    baseline.reply("baongoc", "session_1", intro)
    advanced.reply("baongoc", "session_1", intro)

    # Same-session check: baseline remembers in the same thread
    same_base = baseline.reply("baongoc", "session_1", "Mình tên gì?")["response"].casefold()
    assert "bảo ngọc" in same_base

    # Cross-session check: fresh thread + restarted AdvancedAgent instance
    question = "Mình tên gì, đang sống ở đâu, làm nghề gì và đồ uống yêu thích là gì?"
    base_cross = baseline.reply("baongoc", "session_2", question)["response"].casefold()
    assert "bảo ngọc" not in base_cross
    assert "đà lạt" not in base_cross
    assert baseline.memory_file_size("baongoc") == 0

    restarted = AdvancedAgent(cfg, force_offline=True)
    adv_cross = restarted.reply("baongoc", "session_2", question)["response"].casefold()
    assert "bảo ngọc" in adv_cross
    assert "đà lạt" in adv_cross
    assert "data engineer" in adv_cross
    assert "trà ô long" in adv_cross
    assert restarted.memory_file_size("baongoc") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt token load of Baseline vs Advanced over a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(25):
        msg = f"Lượt thảo luận dài số {idx}: " + ("phân tích kiến trúc bộ nhớ agent và đánh đổi chi phí token " * 8)
        baseline.reply("stress_user", "long_thread", msg)
        advanced.reply("stress_user", "long_thread", msg)

    assert advanced.compaction_count("long_thread") > 0
    assert baseline.compaction_count("long_thread") == 0
    assert 0 < advanced.prompt_token_usage("long_thread") < baseline.prompt_token_usage("long_thread")


def test_unseen_user_correction_noise_and_shared_thread_isolation(tmp_path: Path) -> None:
    """Case outside dataset: unseen facts, correction, noise rejection, and user isolation on identical thread IDs."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    # User 1 learns, corrects, and sends noise
    agent.reply("user_one", "shared_t", "Mình tên là Thu Hà. Mình đang sống ở Vinh và làm frontend engineer.")
    agent.reply("user_one", "shared_t", "Mình không còn ở Vinh, giờ mình chuyển sang sống ở Cần Thơ.")
    agent.reply("user_one", "shared_t", "Singapore chỉ là nơi đi công tác hai ngày, mình không sống ở đó.")
    agent.reply("user_one", "shared_t", "Designer chỉ là câu đùa, nghề hiện tại của mình vẫn là frontend engineer.")

    # User 2 uses the EXACT same thread_id with different facts
    agent.reply("user_two", "shared_t", "Mình tên là Quốc Anh. Mình đang sống ở Hải Phòng và làm security engineer.")

    ans1 = agent.reply("user_one", "fresh_t", "Mình tên gì, đang ở đâu và làm nghề gì?")["response"].casefold()
    assert "thu hà" in ans1 and "cần thơ" in ans1 and "frontend engineer" in ans1
    assert "vinh" not in ans1 and "singapore" not in ans1 and "designer" not in ans1
    assert "quốc anh" not in ans1 and "hải phòng" not in ans1

    ans2 = agent.reply("user_two", "fresh_t", "Mình tên gì, đang ở đâu và làm nghề gì?")["response"].casefold()
    assert "quốc anh" in ans2 and "hải phòng" in ans2 and "security engineer" in ans2
    assert "thu hà" not in ans2 and "cần thơ" not in ans2


def test_bonus_b1_confidence_threshold_blocks_hedged_facts(tmp_path: Path) -> None:
    """Bonus B1: verify `confidence_threshold` filters low-confidence hedged statements vs high-confidence facts."""

    hedged_msg = "Có lẽ mình sẽ chuyển sang sống ở Tokyo. Hình như đồ uống yêu thích là trà sữa."
    certain_msg = "Mình tên là Gia Huy. Mình đang sống ở Huế."

    # Strict threshold (default 0.7): hedged facts are rejected, certain facts are saved.
    strict_cfg = dataclasses.replace(make_config(tmp_path / "strict"), confidence_threshold=0.7)
    strict_agent = AdvancedAgent(strict_cfg, force_offline=True)
    strict_agent.reply("giahuy", "t1", certain_msg)
    strict_agent.reply("giahuy", "t1", hedged_msg)
    strict_facts = strict_agent.profile_store.facts("giahuy")
    assert strict_facts.get("name") == "Gia Huy"
    assert strict_facts.get("location") == "Huế"
    assert "favorite_drink" not in strict_facts

    # Permissive threshold (0.2): hedged facts overwrite/enter profile (demonstrating threshold effect).
    loose_cfg = dataclasses.replace(make_config(tmp_path / "loose"), confidence_threshold=0.2)
    loose_agent = AdvancedAgent(loose_cfg, force_offline=True)
    loose_agent.reply("giahuy", "t1", certain_msg)
    loose_agent.reply("giahuy", "t1", hedged_msg)
    loose_facts = loose_agent.profile_store.facts("giahuy")
    assert loose_facts.get("location") == "Tokyo"
    assert loose_facts.get("favorite_drink") == "trà sữa"


def test_bonus_b2_memory_decay_reinforcement_and_staleness(tmp_path: Path) -> None:
    """Bonus B2: deterministic decay test showing reinforcement keeps facts active while old unreinforced facts decay."""

    del tmp_path
    policy = MemoryDecayPolicy(decay_rate=0.1, min_strength=0.35)

    # Turn 0: two facts are learned
    policy.touch("u1", "location", "Huế", current_turn=0)
    policy.touch("u1", "favorite_food", "mì Quảng", current_turn=0)

    # Turns 5 and 10: location is reinforced, favorite_food is never mentioned again
    policy.touch("u1", "location", "Huế", current_turn=5)
    policy.touch("u1", "location", "Huế", current_turn=10)

    # At turn 14: location is still strong (>= 0.35), while favorite_food has decayed (< 0.35)
    loc_strength = policy.strength("u1", "location", current_turn=14)
    food_strength = policy.strength("u1", "favorite_food", current_turn=14)
    assert loc_strength >= 0.35
    assert food_strength < 0.35

    active = policy.active_facts("u1", current_turn=14)
    stale = policy.stale_keys("u1", current_turn=14)
    assert "location" in active
    assert "favorite_food" not in active
    assert "favorite_food" in stale
