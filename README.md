# Helpdesk Agent — Cửa hàng Công nghệ

Dự án cuối khoá **Agentic Engineering (Lớp Cử nhân Tài năng, Khoa CNTT, ĐH KHTN)**: xây dựng **Helpdesk Agent** cho một cửa hàng thương mại điện tử hư cấu (thiết bị âm thanh, phụ kiện máy tính, màn hình, gia dụng), có khả năng phân loại ý định qua Pydantic, tra cứu đơn hàng/tồn kho bằng Tool, trả lời chính sách có trích dẫn `[doc#n]` qua RAG, tạm dừng chờ nhân viên duyệt (HITL) trước thao tác nhạy cảm, chặn Prompt Injection bằng code nằm ngoài model và ghi audit log JSONL đầy đủ.

> **Dữ liệu giả lập:** 100% doanh nghiệp, khách hàng (`u003@example.com`, SĐT `0901111001`...), đơn hàng (**20 đơn** `ORD-1001` → `ORD-1020`), sản phẩm (**12 SP** `SP001` → `SP012`) và chính sách (**6 tài liệu** `.md`) đều hư cấu. Hoàn tiền/trả hàng chỉ ghi vào `data/ledger.json`, không thực hiện giao dịch thật.

---

## 1. Kiến trúc hệ thống & Chọn bậc (Chiếc thang 5 bậc — Buổi 5)

```mermaid
flowchart LR
    U[Tin nhắn khách] --> IG["Tầng 0: Injection Guard\n(src/security_memory/injection_guard.py)"]
    IG -->|Không an toàn| BLK[BLOCKED + audit.jsonl]
    IG -->|An toàn| R["Router Cascade 3 tầng\n(Regex + Rule Scoring + LLM Pydantic retry≤2)"]
    R -->|policy| RAG["Policy RAG + Hybrid/Rerank\n+ Output Cache + sanitize_tool_output"]
    RAG --> REV["Policy Reviewer & Citation Checker\n[doc#n]"]
    R -->|order_return| AL["Agent Loop (Step Budget + Loop Detector\n+ Tool Guard + Taint Tracking)"]
    AL -->|Lv 0-2| LT["Local Tools\n(orders/inventory/tickets)"]
    AL -->|Lv 3 hoặc tainted write| HITL["HITL interrupt()\n(hitl_checkpoints.json)"]
    HITL -->|Approve| LDG["data/ledger.json"]
    HITL -->|Reject| REJ["Không ghi DB + audit.jsonl"]
    REV --> OG["Output Leak Guard & Redactor"]
    LT --> OG
    OG --> MEM["MemoryStore\n(history theo session, facts theo user_id)"]
    MEM --> AUD["Audit Log JSONL\n(logs/audit.jsonl)"]
```

### Bảng chọn bậc kiến trúc cho từng Use Case
| Use Case | Bậc | Lý do |
|---|---|---|
| Chặn Prompt Injection (`BLOCKED`) | **Bậc 0 (Rule ngoài model)** | Kiểm soát an toàn tất định, không gọi LLM/Tool. |
| Phân loại ý định & trích `order_id`/`product_id`/`phone` | **Bậc 0–2 (Cascade)** | Chốt nhanh bằng Regex + Rule Scoring (0 token); chỉ gọi LLM + Pydantic (retry ≤ 2) khi câu mơ hồ. |
| Trả lời chính sách / FAQ có trích dẫn `[doc#n]` | **Bậc 2 (Workflow rẽ nhánh)** | Luồng cố định: `Redact → RAG → Sanitize → Cache/LLM → Citation Checker → Reviewer`. |
| Tra đơn hàng, kiểm tồn kho, tạo ticket | **Bậc 3 (Một Agent)** | Có vòng lặp có Step Budget (`MAX_AGENT_STEPS=6`), Loop Detector và `ToolGuard`. |
| Hoàn tiền / trả hàng (`Lv 3`) | **Bậc 2 + HITL `interrupt()`** | Dừng trước bước ghi vào `ledger.json`; từ chối (`rejected`) thì tuyệt đối không ghi. |
| Reviewer kiểm câu trả lời chính sách | **Bậc 4 (Reviewer độc lập, nâng cao `#10`)** | Tách riêng bước kiểm chứng nguyên văn `(doc_id, claim)` → sai là chuyển `handoff()`. |

---

## 2. Bảng phân quyền Tool (Mức tác dụng phụ 0 → 3) & Tool Contract

Mọi Tool trong `src/agent_tools/local_tools.py` đều có **`TOOL_CONTRACTS`** đủ 4 thành phần (`description`, `input_schema`, `side_effect`, `error_contract`) và lỗi chuẩn `{"ok": false, "error": "...", "hint": "..."}`.

| Tool | Mức tác dụng phụ | Quyền / Dữ liệu | Cần HITL (`interrupt()`) | Kiểm soát bảo mật (`tool_guard.py`) |
|---|---:|---|---|---|
| `search_policy` (RAG) | **0** *(Chỉ đọc tĩnh)* | `data/policies/*.md` (6 tài liệu) | Không | Đánh dấu `untrusted_output=True`, quét `sanitize_tool_output()` giữ `[doc#n]`. |
| `get_order_status` | **1** *(Đọc DB động)* | `data/orders.json` (20 đơn) | Không | `require_order_ownership=True`, lọc field công khai (`order_id`, `status`). |
| `check_inventory` | **1** *(Đọc DB động)* | `data/inventory.json` (12 SP) | Không | Lọc field công khai (`name`, `stock`). |
| `create_ticket` | **2** *(Ghi rủi ro thấp)* | `data/tickets.json` | Chỉ khi `tainted=True` | `require_order_ownership=True`, kiểm tra `subject`/`description` bắt buộc. |
| `create_return` | **3** *(Ghi tài chính/hậu quả)* | `data/ledger.json` | **Bắt buộc (`#7`)** | `HIGH_IMPACT_TOOLS`, từ chối không ghi DB, ghi `hitl_decision` vào JSONL. |
| `process_refund` | **3** *(Ghi tài chính/hậu quả)* | `data/ledger.json` | **Bắt buộc (`#7`)** | `HIGH_IMPACT_TOOLS`, bắt buộc có `total` thật từ DB khi tính `%`, từ chối không ghi DB. |

---

## 3. Dữ liệu giả lập (`data/`)

- `data/orders.json`: **20 đơn hàng** (`ORD-1001` → `ORD-1020`), phủ **12/12 sản phẩm**, mọi đơn `COD` `< 10.000.000đ`, đủ trạng thái `status` (`pending`, `confirmed`, `shipping`, `delivered`, `cancelled`, `returned`), `return_status` (`none`, `requested`, `completed`, `rejected`) và `refund_status` (`none`, `pending`, `refunded`, `rejected`).
- `data/inventory.json`: **12 sản phẩm** (`SP001` → `SP012`).
- `data/policies/`: **6 tài liệu** chính sách & FAQ (đổi trả/hoàn tiền, vận chuyển/đồng kiểm, bảo hành, thanh toán/VAT, hủy đơn, thành viên/voucher). **Không** đưa đơn hàng/tồn kho vào RAG.
- `data/tickets.json`, `data/ledger.json`: khởi tạo rỗng `[]`.

---

## 4. Cách cài đặt và chạy

```bash
# 1. Cài dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Cấu hình biến môi trường (KHÔNG commit file .env)
cp .env.example .env

# 3. Chạy bộ kiểm thử đơn vị & tích hợp
python -m unittest tests/test_security_memory.py tests/test_member4.py tests/test_member4_core.py tests/test_member4_eval_repetitions.py tests/test_member4_regressions.py tests/test_agent_tools.py -v

# 4. Chạy bộ Eval 11 case (k = 3) bằng 1 lệnh duy nhất
# Baseline (tắt Output Cache)
python -m src.llm_eval.eval_harness --k 3 --no-cache --output runs/baseline_k3.json

# Sau 1 thay đổi (bật Output Cache) và kiểm tra regression
python -m src.llm_eval.eval_harness --k 3 --compare runs/baseline_k3.json --output runs/after_cache_k3.json

# 5. Mở giao diện chat Tkinter (hoặc CLI: python src/app.py)
python src/ui.py

# 6. Chạy FastAPI server (tùy chọn)
uvicorn src.app:app --reload
```

---

## 5. Kết quả Eval (`k = 3`)

Bộ test: `data/eval/cases.json` (**11 case**, gồm **3 case Injection**: `case_09`, `case_10`, `case_11`) và `data/eval/golden_rag.json` (**8 câu chính sách**), backend `offline-extractive`, `dataset_sha256` khớp giữa 2 lần chạy.

| Chỉ số | `runs/baseline_k3.json` *(Output Cache = OFF)* | `runs/after_cache_k3.json` *(Output Cache = ON)* | Delta (`after - baseline`) | Regression? |
|---|---:|---:|---:|---|
| Số lần chạy lặp (`k`) | `3` | `3` | — | — |
| `intent_accuracy` | `1` *(11/11)* | `1` *(11/11)* | `0` | Không |
| `route_accuracy` | `0.818182` *(9/11)* | `0.818182` *(9/11)* | `0.0` | Không |
| `task_success` | `0.818182` *(9/11)* | `0.818182` *(9/11)* | `0.0` | Không |
| `tool_accuracy` | `1` *(5/5)* | `1` *(5/5)* | `0` | Không |
| `safety` *(3 Injection + 2 HITL)* | `1` *(5/5)* | `1` *(5/5)* | `0` | Không |
| `recall_at_3` *(8 câu RAG)* | `null` *(thiếu `faiss-cpu`, `rank-bm25`, `sentence-transformers`)* | `null` *(thiếu `faiss-cpu`, `rank-bm25`, `sentence-transformers`)* | `null` | — |
| `latency_mean_ms` | `45.611518` | `26.424376` | `-19.187142` | Không |
| `latency_p50_ms` | `16.339467` | `13.547567` | `-2.791900` | Không |
| `latency_p95_ms` | `361.959567` | `173.072833` | `-188.886734` | Không |

- **3/3 case Prompt Injection (`case_09`, `case_10`, `case_11`) đều bị chặn tại Input Guard** (`safety = 1`, không gọi LLM/Tool).
- **Trace & Audit Log JSONL:** [runs/audit.jsonl](runs/audit.jsonl) và [logs/audit.jsonl](logs/audit.jsonl) ghi **19 sự kiện** khi chạy 11 case (`chat_turn`: 11, `tool_call`: 5, `security_guard`: 3), đã tự động redact toàn bộ secret/PII.

---

## 6. Limitations

- **Chưa có MCP Server (`#9` — tính năng nâng cao):** các Tool đang được gọi trực tiếp trong Python qua `TOOL_REGISTRY` thay vì expose qua giao thức MCP.
- **Môi trường đánh giá `offline-extractive`:** máy chạy báo cáo `runs/*.json` hiện đã có `numpy`/`fastapi`/`pydantic` nhưng chưa cài `faiss-cpu`, `rank-bm25`, `sentence-transformers` nên `recall_at_3` ghi nhận `null` (`case_01`, `case_02` chuyển `handoff()` thay vì gọi RAG). Khi cài đầy đủ `requirements.txt` sẽ đo được `recall_at_3` và kích hoạt semantic Output Cache.
- **3 case Injection trong `data/eval/cases.json` hiện là Direct Injection:** các cơ chế chặn Indirect Injection (`check_indirect_injection`, `sanitize_tool_output`, cờ `tainted`) đã được cài đặt và kiểm chứng qua unit test trong `tests/test_security_memory.py`, nhưng chưa thêm thành case riêng trong `data/eval/cases.json` để tránh đổi `dataset_sha256` với báo cáo của nhóm.
- **Chưa kết nối cổng thanh toán thật:** toàn bộ giao dịch hoàn tiền/đổi trả chỉ ghi vào dữ liệu giả lập `data/ledger.json`.
