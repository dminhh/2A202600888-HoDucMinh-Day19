# 2A202600888-HoDucMinh-Day19

## Lab: Xây dựng hệ thống GraphRAG với Knowledge Graph

---

## Phần 3: Hướng dẫn thực hiện từng bước

### Bước 1: Trích xuất thực thể và quan hệ (Indexing)

Sử dụng LLM để đọc bộ dữ liệu "Tech Company Corpus" và chuyển đổi thành các bộ ba (Triples).

**Input:** `"OpenAI được thành lập bởi Sam Altman và Elon Musk vào năm 2015."`

**Output (Triples):**
- `(OpenAI, FOUNDED_BY, Sam Altman)`
- `(OpenAI, FOUNDED_BY, Elon Musk)`
- `(OpenAI, FOUNDED_IN, 2015)`

---

### Bước 2: Xây dựng đồ thị (Construction)

Đẩy dữ liệu vào một trong ba công cụ sau:

| Lựa chọn | Công cụ | Mô tả |
|----------|---------|-------|
| A | **NetworkX** | Phù hợp để chạy offline trong Notebook |
| B | **Neo4j** | Khuyên dùng nếu muốn trực quan hóa các mối liên kết bằng mắt thường |
| C | **NodeRAG** | Giải pháp trọn gói (all-in-one) đã được tối ưu sẵn logic tìm kiếm |

---

### Bước 3: Thực thi truy vấn (Querying)

Viết hàm xử lý truy vấn theo logic:

1. Nhận câu hỏi từ người dùng.
2. Trích xuất thực thể chính trong câu hỏi (ví dụ: `"Google"`).
3. Tìm node tương ứng trong đồ thị và duyệt (traverse) các node lân cận trong phạm vi **2-hop**.
4. Gộp các thông tin tìm được thành một đoạn văn (Textualization) và gửi cho LLM.

---

### Bước 4: So sánh và Đánh giá (Evaluation)

Chạy thử **5 câu hỏi phức tạp** trên cả hai hệ thống:

1. **Flat RAG**: Chỉ dùng ChromaDB/Faiss.
2. **GraphRAG**: Dùng đồ thị vừa xây dựng.

> **Yêu cầu:** Ghi lại các trường hợp Flat RAG bị ảo giác (hallucination) nhưng GraphRAG trả lời đúng.

---

## Đề xuất công cụ

| Mục tiêu | Tool gợi ý | Lý do |
|----------|------------|-------|
| Dễ bắt đầu | **NodeRAG** | Tích hợp sẵn logic GraphRAG, không cần cấu hình database phức tạp |
| Trực quan hóa tốt nhất | **Neo4j** | Giao diện đồ họa giúp "thấy" được tri thức đang được kết nối như thế nào |
| Nghiên cứu thuật toán | **NetworkX** | Cho phép can thiệp sâu vào các thuật toán toán học của đồ thị |

---

## Deliverables

Nộp báo cáo bao gồm:

1. **Mã nguồn**: File `.py` hoặc `.ipynb`
2. **Ảnh chụp màn hình** đồ thị tri thức đã xây dựng (từ Neo4j hoặc Matplotlib)
3. **Bảng so sánh** kết quả 20 câu hỏi benchmark giữa Flat RAG và GraphRAG
4. **Phân tích ngắn gọn** về chi phí (Token usage, time) khi xây dựng đồ thị