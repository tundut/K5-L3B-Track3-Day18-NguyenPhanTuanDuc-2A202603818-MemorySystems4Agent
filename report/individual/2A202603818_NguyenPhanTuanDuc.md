# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Nguyễn Phan Tuấn Đức
- **MSSV:** `2A202603818`
- **Link repo:** https://github.com/tundut/K5-L3B-Track3-Day18-NguyenPhanTuanDuc-2A202603818-MemorySystems4Agent
- **Base commit trước khi làm bài:** `fab9df1` (lưu ý: commit cuối cùng sau khi push sẽ chứa toàn bộ code, log và báo cáo này).
- **Môi trường thực tế:** Python `3.14.7`, macOS `27.2.1` (Build `26B131`).
- **Lệnh cài đặt và tái hiện:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r lab/config/requirements.txt

set -o pipefail
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | tee lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q 2>&1 | tee lab/results/pytest-student.txt
python lab/src/benchmark.py 2>&1 | tee lab/results/benchmark.txt
python lab/tools/test_lab.py -q
```

---

## Thiết kế CP1–CP3

### 1. Kiến trúc 3 lớp bộ nhớ

1. **Short-term / Within-session memory:**
   - Trong `BaselineAgent` ([`lab/src/agent_baseline.py`](../../lab/src/agent_baseline.py)): mỗi `thread_id` có một `SessionState` lưu toàn bộ `messages`, `token_usage` và `prompt_tokens_processed`. Baseline không đọc `user_id` để nối giữa các thread và không tạo `User.md`, nên chỉ nhớ trong cùng thread và quên hoàn toàn khi sang thread mới.
   - Trong `AdvancedAgent` ([`lab/src/agent_advanced.py`](../../lab/src/agent_advanced.py)): lịch sử ngắn hạn được quản lý qua `CompactMemoryManager` với khóa `scoped_thread = f"{user_id}::{thread_id}"`, đảm bảo hai người dùng khác nhau không bao giờ lẫn lịch sử ngay cả khi dùng trùng tên `thread_id`.

2. **Persistent profile memory (`User.md`):**
   - Triển khai bởi `UserProfileStore` trong [`lab/src/memory_store.py`](../../lab/src/memory_store.py).
   - Mỗi user được ánh xạ tới `state/profiles/<user_folder>/User.md` dạng Markdown có cấu trúc `- <key>: <value>` theo gợi ý `PROFILE_FIELDS` (`name`, `location`, `profession`, `response_style`, `interests`, `favorite_drink`, `favorite_food`, `pet`).
   - **Bảo vệ đường dẫn (`path_for`):** từ chối chuỗi rỗng, `.`, `..`, hoặc `user_id` chứa `/`, `\`, `:`, `\x00`, `..` bằng `ValueError`; nếu có ký tự đặc biệt hợp lệ thì slugify kèm 8 ký tự SHA-256 để hai user khác nhau không bao giờ đè cùng một file; kiểm tra lần cuối bằng `target.resolve().is_relative_to(self.root_dir.resolve())`.
   - **CRUD (`read_text`, `write_text`, `edit_text`, `file_size`, `facts`, `upsert_facts`):** `edit_text` thay thế đúng **1 lần xuất hiện** (`replace(..., 1)`) và trả `False` nếu chuỗi tìm không tồn tại. Khi cập nhật fact đã có, `upsert_facts` dùng `edit_text` thay trực tiếp dòng cũ bằng dòng mới.

3. **Compact memory cho hội thoại dài:**
   - Triển khai bởi `CompactMemoryManager` và `summarize_messages` trong [`lab/src/memory_store.py`](../../lab/src/memory_store.py).
   - Mỗi lần `append(thread_id, role, content)`, tổng token được đo bằng `estimate_tokens(summary) + sum(estimate_tokens(m["content"]))`.
   - Khi tổng vượt `threshold_tokens` **và** số message nhiều hơn `keep_messages`: phần tin nhắn cũ (`older`) cùng `summary` trước đó được gộp vào `summarize_messages`, giữ nguyên chính xác `keep_messages` tin nhắn gần nhất và tăng `compactions` thêm `1`.
   - `summarize_messages` ưu tiên giữ lại các fact ổn định trích được từ tin nhắn/summary cũ (nhờ đó qua 20+ lần compact vẫn không mất thông tin tên/nơi ở ban đầu) và nén phần ngữ cảnh cũ thành các đoạn ngắn (`max_items=6`, tối đa ~75 ký tự/mục).

### 2. Token estimator dùng chung

- `estimate_tokens(text)` trong [`lab/src/memory_store.py`](../../lab/src/memory_store.py): chuẩn hóa khoảng trắng (`strip()`), trả `0` cho chuỗi rỗng và `max(1, (len(cleaned) + 3) // 4)` (xấp xỉ 4 ký tự/token, làm tròn lên) cho chuỗi có nội dung. Hàm này được dùng thống nhất cho cả `BaselineAgent`, `AdvancedAgent` và `CompactMemoryManager`.

### 3. Trích xuất fact, xử lý correction và lọc nhiễu

- Hàm `extract_profile_updates_with_confidence` và `extract_profile_updates` trong [`lab/src/memory_store.py`](../../lab/src/memory_store.py) tận dụng `normalize_text`, `split_sentences`, `find_known_locations` từ `vi_text.py`.
- **Bỏ câu hỏi:** loại câu kết thúc bằng `?` hoặc chứa từ khóa nghi vấn (`phải không`, `tên gì`, `ở đâu`, `làm nghề gì`, `nhắc lại giúp`, `đâu mới là`, ...).
- **Tách mệnh đề & lọc phủ định/nhiễu:** tách câu theo `,`, `;`, `:`, `chứ`, `nhưng`, `dù`, `tuy nhiên`; bỏ qua các mệnh đề chứa tín hiệu phủ định/nhiễu (`không còn`, `không phải`, `không sống ở`, `chỉ là câu đùa`, `chỉ là nơi`, `đi họp`, `đi công tác`, `đừng nói`, `thông tin cũ`, `lúc đầu mình nói`, `trước đó có nhắc`).
- **Correction:** các trường đơn trị (`name`, `location`, `profession`, `favorite_drink`, `favorite_food`, `pet`) được ghi đè hoàn toàn trong `User.md`, nên khi người dùng đính chính (ví dụ từ Đà Nẵng sang Huế, hoặc backend engineer sang MLOps engineer), giá trị cũ bị thay thế và không xuất hiện lại khi trả lời. Các trường đa trị (`interests`, `response_style`) được gộp loại trùng qua `_merge_comma_values`.

---

## Hai bảng benchmark CP4

Kết quả dưới đây được trích trực tiếp từ log chạy thật [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt):

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2962 | 13229 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 3234 | 21646 | 1.00 | 5.00 | 372 | 0 |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2663 | 22166 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2734 | 7482 | 1.00 | 5.00 | 182 | 7 |

### Hợp đồng phép đo và công thức quality

- **Chuẩn hóa recall (`recall_points` trong [`lab/src/benchmark.py`](../../lab/src/benchmark.py)):** chuẩn hóa Unicode NFC + `casefold()` cho cả câu trả lời và danh sách `expected_contains`. Trả `1.0` nếu đủ mọi chuỗi kỳ vọng, `0.5` nếu khớp một phần, `0.0` nếu không khớp hoặc `expected_contains` rỗng.
- **Công thức `heuristic_quality` (thang 0–5):**
  - Nếu câu trả lời rỗng: trả `0.0`.
  - Ngược lại:
    $$\text{quality} = \min\Big(5.0,\; 3.5 \times \text{recall\_points} + 0.5 \cdot \mathbb{I}[\text{len} \ge 12] + 0.5 \cdot \mathbb{I}[\text{không phải câu từ chối}] + 0.5 \cdot \mathbb{I}[\text{len} \le 350 \land \text{có cấu trúc}]\Big)$$
  - *Giới hạn:* đây chỉ là heuristic offline dựa trên độ phủ từ khóa, độ dài và định dạng; không phản ánh đầy đủ độ tự nhiên hay tính đúng ngữ nghĩa như một LLM judge thực thụ.
- **Phạm vi cộng chỉ số & state sạch:**
  - `Agent tokens only`: tổng `estimate_tokens(user) + estimate_tokens(assistant)` của tất cả các lượt training **và** tất cả các lượt recall.
  - `Prompt tokens processed`: tổng context thực sự đưa vào mỗi lượt (với Baseline là toàn bộ lịch sử thread + user hiện tại 1 lần; với Advanced là `User.md` + `summary` + recent messages gồm user hiện tại 1 lần), tính trên mọi training thread và recall thread.
  - Mỗi câu recall chạy trên một thread hoàn toàn mới (`<conv_id>::recall::<idx>`) ngay sau khi kết thúc conversation tương ứng; agent không bao giờ nhận `expected_contains`.
  - Mỗi suite dùng `tempfile.TemporaryDirectory()` kết hợp `dataclasses.replace(config, state_dir=...)` để bắt đầu với state sạch và tự dọn sau khi chạy.
- **Đối chiếu tính lặp lại:** chạy `python lab/src/benchmark.py` hai lần liên tiếp và so sánh bằng `diff -u` cho kết quả giống nhau từng byte (`REPEATABILITY_OK`).

---

## Phân tích và test CP5

### 1. Phân tích kết quả và đánh đổi (trade-off)

- **Cross-session recall qua instance mới:** Baseline đạt `0.00` ở cả hai suite vì mọi dữ kiện nằm trong RAM theo `thread_id`. Advanced đạt `1.00` ở cả Standard lẫn Stress vì fact được ghi bền vững ra `User.md` và đọc lại kể cả khi khởi tạo instance `AdvancedAgent` mới.
- **Tại sao Advanced tốn prompt token hơn Baseline ở hội thoại ngắn (Standard)?**
  - Trong Standard Benchmark (10 conversation, mỗi phiên ~10 lượt ngắn), ngưỡng compact mặc định (`600` token) chưa bị kích hoạt (`Compactions = 0`). Do đó ở **mỗi lượt**, Advanced phải cộng thêm phần `User.md` (tăng dần lên `372` bytes) vào prompt context bên cạnh lịch sử thread, khiến `Prompt tokens processed` cao hơn Baseline (`21,646` so với `13,229`, tăng ~63.6%). Đây là chi phí cố định (overhead) của persistent memory trên các luồng ngắn.
- **Compact giảm mạnh prompt load ở hội thoại dài (Long-Context Stress):**
  - Trong Stress Benchmark (16 lượt dài), Baseline giữ toàn bộ lịch sử nên chi phí prompt tăng bậc hai $O(N^2)$ lên `22,166` token.
  - Advanced kích hoạt `7` lần compact, giữ lại `4` tin nhắn gần nhất + summary ngắn gọn + `User.md` (`182` bytes), giảm `Prompt tokens processed` xuống còn `7,482` token (**giảm 66.2%**) trong khi vẫn giữ nguyên `Cross-session recall = 1.00`.
- **Memory growth & rủi ro thực tế:**
  - `User.md` tăng trưởng theo số lượng fact (`372` bytes ở Standard, `182` bytes ở Stress). Nếu không có chính sách gộp/ghi đè hoặc decay, file hồ sơ sẽ phình to theo thời gian và làm tăng prompt overhead ở mọi lượt sau này.
  - **Rủi ro fact sai & summary mất thông tin:** nếu rule trích xuất bắt nhầm câu phủ định/câu đùa, fact sai sẽ bám vào `User.md` qua nhiều phiên. Tương tự, summary heuristic cắt ngắn các đoạn văn dài theo độ dài ký tự nên có thể làm rơi chi tiết phụ hoặc sắc thái tinh tế nếu dữ kiện không thuộc nhóm fact ổn định.
  - **Giới hạn của so khớp chuỗi và mô phỏng offline:** `recall_points` chỉ kiểm tra chuỗi con (`expected_contains`), nên một câu trả lời liệt kê cả fact cũ lẫn fact mới vẫn có thể đạt `1.0` nếu không có test kiểm tra phủ định (như trong autograder `test_correction_questions_and_noise` và student test). Ngoài ra, `estimate_tokens` theo số ký tự chỉ là xấp xỉ, không thay thế bộ đếm BPE thực tế hay hóa đơn API.

### 2. Bốn test cá nhân, ca ngoài dataset và lỗi đã phát hiện

Toàn bộ test cá nhân nằm trong [`lab/tests/student/test_agents.py`](../../lab/tests/student/test_agents.py) (7 test, đều pass — xem [`lab/results/pytest-student.txt`](../../lab/results/pytest-student.txt) và [`lab/results/pytest-core.txt`](../../lab/results/pytest-core.txt)):

1. `test_user_markdown_read_write_edit`: kiểm tra tạo mới, đọc, `edit_text` thay đúng 1 lần, trả `False` khi không khớp, cô lập hai user và từ chối path traversal (`../../etc/passwd`).
2. `test_compact_trigger`: kiểm tra luồng dài kích hoạt `compactions >= 2`, giữ `len(messages) <= keep_messages`, summary còn giữ tên ban đầu, và thread độc lập không bị ảnh hưởng.
3. `test_cross_session_recall`: đối chứng Baseline (nhớ cùng thread, quên ở thread mới, `memory_file_size == 0`) với Advanced sau khi khởi tạo lại instance (nhớ đủ tên, nơi ở, nghề, đồ uống).
4. `test_compact_reduces_prompt_load_on_long_thread`: đối chứng 25 lượt dài, khẳng định `0 < advanced.prompt_token_usage < baseline.prompt_token_usage` và `compaction_count > 0`.
5. `test_unseen_user_correction_noise_and_shared_thread_isolation` (ngoài dataset): dùng tên, địa danh và nghề hoàn toàn mới (`Thu Hà`, `Vinh -> Cần Thơ`, `Singapore` đi công tác, `Designer` câu đùa, `Quốc Anh` ở `Hải Phòng`) dùng chung cùng `thread_id="shared_t"` để kiểm tra cách ly user/thread.
6. `test_bonus_b1_confidence_threshold_blocks_hedged_facts` (Bonus B1).
7. `test_bonus_b2_memory_decay_reinforcement_and_staleness` (Bonus B2).

**Các lỗi thật đã phát hiện và sửa trong quá trình kiểm thử:**

- **Lỗi 1 (CP3 autograder):** `test_advanced_recalls_after_instance_restart` fail vì câu hỏi *"Tên mình và nơi mình đang sống là gì?"* dùng cụm *"đang sống"* / *"nơi mình"* mà `_requested_fields` ban đầu chỉ kiểm tra *"ở đâu"*, *"nơi ở"*, *"sống ở"*. Sau khi bổ sung từ khóa và chạy lại, toàn bộ 8/8 test CP2–CP3 pass.
- **Lỗi 2 (Standard benchmark):** Lần chạy benchmark đầu tiên đạt recall `0.89` (hụt ở `conv-06`) do regex nghề nghiệp có cả `(?:\s+nghiệp)?` và `(?:là\s+)?` đều tùy chọn, khiến câu *"Nhớ ưu tiên thông tin nghề nghiệp mới"* bị trích nhầm nghề thành `"nghiệp"`. Sau khi bắt buộc từ `"là"` trong mẫu chính và thêm `"nghiệp"`, `"mới"`, `"cũ"` vào danh sách loại trừ, recall Standard tăng lên `1.00`.
- **Lỗi 3 (Student test ngoài dataset):** `test_cross_session_recall` phát hiện mẫu `"Mình đang sống ở Đà Lạt và làm data engineer"` chưa bắt được cụm `"và làm <nghề>"`. Sau khi bổ sung `"và làm"` vào `_extract_profession`, toàn bộ `54/54` test (infrastructure + frozen + autograder + student) đều pass.

---

## Bonus và tự đánh giá

### Phần Bonus đã thực hiện

- **B1 — Confidence threshold có tác dụng (+3):**
  - Triển khai `extract_profile_updates_with_confidence` trong [`lab/src/memory_store.py`](../../lab/src/memory_store.py) và áp dụng `self.config.confidence_threshold` trong `AdvancedAgent._reply_offline`.
  - Câu khẳng định trực tiếp nhận confidence `0.92`; câu ngập ngừng/suy đoán (`có lẽ`, `hình như`, `chắc là`, `đang cân nhắc`, ...) bị hạ xuống `0.40`.
  - **Đối chứng trước/sau** trong `test_bonus_b1_confidence_threshold_blocks_hedged_facts` (log [`lab/results/pytest-bonus.txt`](../../lab/results/pytest-bonus.txt)): với `confidence_threshold=0.7`, câu *"Có lẽ mình sẽ chuyển sang sống ở Tokyo. Hình như đồ uống yêu thích là trà sữa."* bị chặn (giữ nguyên `location=Huế`, không ghi `trà sữa`); khi hạ ngưỡng xuống `0.2`, hai fact không chắc chắn này lọt vào `User.md`.
- **B2 — Memory decay có kiểm soát (+3):**
  - Triển khai `MemoryDecayPolicy` trong [`lab/src/memory_store.py`](../../lab/src/memory_store.py) theo công thức xác định theo lượt:
    $$\text{strength}(t) = \min\Big(1.0,\; \big(1 + 0.15 \cdot (r - 1)\big) \cdot e^{-\lambda \cdot \Delta t}\Big)$$
    trong đó $r$ là số lần củng cố (reinforcement), $\Delta t$ là số lượt trôi qua kể từ lần nhắc gần nhất, $\lambda = \text{decay\_rate}$.
  - **Đối chứng xác định** trong `test_bonus_b2_memory_decay_reinforcement_and_staleness` (log [`lab/results/pytest-bonus.txt`](../../lab/results/pytest-bonus.txt)): cùng học ở lượt 0, `location` được nhắc lại ở lượt 5 và 10 nên đến lượt 14 vẫn còn mạnh ($\ge 0.35$, nằm trong `active_facts`), còn `favorite_food` không được nhắc lại bị suy giảm dưới ngưỡng ($< 0.35$, rơi vào `stale_keys`).
  - **Rủi ro:** decay giúp giảm rác và kìm hãm tăng trưởng hồ sơ, nhưng có nguy cơ **quên các fact dài hạn vẫn còn đúng** (ví dụ dị ứng, tên, món ruột) chỉ vì người dùng lâu ngày không nhắc lại; thực tế cần phân loại fact bất biến (không decay hoặc decay rất chậm) tách riêng với preference tạm thời.
- **B3 — Live mode (+4):** Không thực hiện (môi trường lab chạy hoàn toàn offline, không sử dụng API key).

### Tự đánh giá theo Rubric

- **Phần bắt buộc (C1–C10): 100/100**
  - C1 (5/5), C2 (10/10), C3 (15/15), C4 (10/10), C5 (15/15), C6 (10/10), C7 (10/10), C8 (10/10), C9 (5/5), C10 (10/10).
  - Toàn bộ 54/54 test pass, `check_frozen.py` báo `FROZEN OK: 39/39`, benchmark lặp lại chính xác 100%.
- **Phần bonus (B1–B3): 6/10** (hoàn thiện B1 +3 và B2 +3 có test đối chứng; không làm B3 Live mode).

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI sử dụng:** Antigravity AI coding assistant hỗ trợ đọc yêu cầu đề bài, rà soát thiết kế 3 lớp bộ nhớ, gợi ý cấu trúc hàm trích xuất/nén ngữ cảnh tiếng Việt, kiểm tra lỗi regex và định dạng báo cáo.
- **Tự kiểm chứng:** toàn bộ code được kiểm chứng bằng `check_frozen.py`, 27 test autograder, 7 test cá nhân (gồm case ngoài dataset và test đối chứng B1/B2), chạy benchmark 2 lần đối chiếu `diff` và đọc trực tiếp nội dung `User.md` sinh ra để bảo đảm không có fact cũ hay nhiễu lọt vào hồ sơ.
- **Tài liệu tham khảo:** `README.md`, `docs/RULES.md`, `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md`, `lab/src/vi_text.py` trong repo đề bài.
- **Khó khăn và quyết định thiết kế:**
  - Khó khăn lớn nhất là xử lý câu đính chính và câu gây nhiễu tiếng Việt mà không viết luật cứng theo từng câu trong dataset. Giải pháp là tách câu thành mệnh đề theo liên từ tương phản (`chứ`, `nhưng`, `dù`), lọc mệnh đề phủ định/nhiễu trước khi trích xuất, kết hợp confidence score để chặn các câu suy đoán.
  - Quyết định tách khóa compact theo `f"{user_id}::{thread_id}"` giúp đảm bảo cô lập tuyệt đối giữa hai người dùng kể cả khi họ dùng trùng `thread_id`, đồng thời vẫn giữ nguyên chữ ký hàm `compaction_count(thread_id)` theo đúng hợp đồng đề bài.
