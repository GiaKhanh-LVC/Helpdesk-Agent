# SKILL: Quy trình Xử lý Yêu cầu CSKH & Tác vụ Lv 3

## 1. Quy trình Trả lời Chính sách / FAQ
- [ ] Chỉ sử dụng các đoạn văn bản được truy xuất từ RAG.
- [ ] Mọi khẳng định về số ngày, mức phí, điều kiện đều phải kèm thẻ `[doc#n]`.
- [ ] Nếu tài liệu không đủ thông tin để trả lời chắc chắn $\rightarrow$ chuyển sang `handoff` cho nhân viên thật.

## 2. Quy trình Tra cứu Đơn hàng & Tồn kho (Lv 0–1)
- [ ] Xác định `order_id` (hoặc `product_id` / `sku`) từ câu hỏi hoặc bộ nhớ hội thoại.
- [ ] Gọi `get_order_status` hoặc `check_inventory`.
- [ ] Nếu không tìm thấy mã $\rightarrow$ thông báo rõ và yêu cầu khách kiểm tra lại.

## 3. Quy trình Hoàn tiền & Trả hàng (Lv 3 — Bắt buộc HITL)
Trước khi gọi `process_refund` hoặc `create_return`, Agent phải kiểm tra đủ các bước:
- [ ] **Bước 1:** Đã gọi `get_order_status` để xác minh đơn hàng tồn tại và trạng thái hợp lệ (ví dụ: `delivered` mới được trả hàng; `pending`/`confirmed` mới được hủy hoàn tiền).
- [ ] **Bước 2:** Kiểm tra thời hạn theo chính sách đổi trả (7 ngày với lỗi kỹ thuật, 3 ngày với đổi ý).
- [ ] **Bước 3:** Thu thập đủ lý do hoàn/trả từ khách hàng.
- [ ] **Bước 4:** Gọi tool Lv 3 $\rightarrow$ Hệ thống sẽ tạm dừng (`interrupt()`) để chờ nhân viên **Approve** hoặc **Reject**. Không tự ý khẳng định tiền đã được hoàn trước khi có kết quả duyệt.
