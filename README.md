# AI-based Malicious URL Detection

## Problem

Hiện nay các hệ thống bảo mật thường dùng:

* blacklist
* reputation database

để chặn link độc hại.

Ví dụ:

Nếu URL nằm trong blacklist → block.

Tuy nhiên:

* attacker tạo domain mới liên tục,
* phishing URLs tồn tại rất ngắn,
* URL có thể fake giống thật,
* blacklist không cập nhật kịp.

Do đó:

URL không nằm trong blacklist ≠ URL an toàn.

---

# Mục tiêu

Dùng AI/Machine Learning để:

* phân tích URL,
* dự đoán:

  * benign
  * phishing
  * malware
  * scam

ngay cả khi URL chưa từng xuất hiện trước đó.

---

# Research Gap

## 1. Zero-day URLs

Model khó detect URL mới hoàn toàn.

## 2. Adversarial URLs

Attacker chỉnh URL để qua mặt AI.

Ví dụ:

* g00gle.com
* paypaI.com

## 3. Overfitting lexical features

Model học shortcut như:

* .xyz = malicious

thay vì hiểu thật sự.

## 4. Dataset bias

Benign và malicious URLs không cân bằng.

## 5. Real-world generalization

Accuracy cao trên dataset nhưng giảm mạnh ngoài thực tế.

---

# Paper nổi bật

## URLNet: Learning a URL Representation with Deep Learning for Malicious URL Detection

Ý tưởng chính:

* Không dùng handcrafted features quá nhiều.
* Deep learning học trực tiếp từ raw URL string.

---

# URLNet hoạt động như nào?

Pipeline:

Raw URL
↓
Character embedding
+
Word embedding
↓
CNN
↓
Feature fusion
↓
Classifier
↓
Benign / Malicious

---

# Character-level learning

Ví dụ:

* g00gle-login.com

Model học:

* typo attack
* obfuscation
* suspicious patterns

---

# Word-level learning

Ví dụ token:

* secure
* login
* verify
* update

Model học semantic phishing tokens.

---

# Dataset (Dữ liệu sử dụng)

Dự án này sử dụng 4 bộ dữ liệu mã nguồn mở uy tín nhất hiện nay để huấn luyện mô hình. Dữ liệu được phân chia thành 2 nhóm chính: XẤU (Malicious) và TỐT (Benign).

## 🔴 Nhóm XẤU (Malicious URLs - Nhãn 1)
Đây là các đường link chứa mã độc hoặc lừa đảo.
1. **PhishTank:** http://data.phishtank.com/data/online-valid.csv
   - Phân loại: Lừa đảo (Phishing).
   - Đặc điểm: Được con người xác thực (Crowdsourced), độ tin cậy tuyệt đối. Cập nhật mỗi giờ.
2. **URLhaus:** https://urlhaus.abuse.ch/downloads/text/
   - Phân loại: Mã độc (Malware).
   - Đặc điểm: Chứa các link trực tiếp phát tán mã độc. Cập nhật mỗi 5 phút.
3. **OpenPhish:** https://openphish.com/feed.txt
   - Phân loại: Lừa đảo Zero-day (Zero-day Phishing).
   - Đặc điểm: Được quét và phát hiện tự động bằng AI, bắt được các trang lừa đảo cực mới. Cập nhật mỗi 12 giờ.

## 🟢 Nhóm TỐT (Benign URLs - Nhãn 0)
Đây là các đường link thuộc các website sạch, phổ biến và an toàn.
1. **Tranco Top 1 Million:** https://tranco-list.eu/top-1m.csv.zip
   - Phân loại: Website an toàn (Safe/Benign).
   - Đặc điểm: Danh sách 1 triệu tên miền uy tín nhất thế giới, được tổng hợp từ Google Chrome UX, Cloudflare (thay thế cho Alexa Top 1M đã đóng cửa). Cập nhật mỗi ngày.

---

# Labeling

Ví dụ:

* google.com → benign
* paypal-login.xyz → malicious

---

# Training

Supervised learning:

URL + Label
↓
Train CNN/Transformer/XGBoost
↓
Predict malicious probability

---

# Hướng model phổ biến

## Traditional ML

* Random Forest
* XGBoost
* SVM

## Deep Learning

* CNN
* LSTM
* Transformer
* BERT

---

# Hướng research mới

## 1. Transformer-based URL detection

URL được xem như NLP sequence.

## 2. Multimodal phishing detection

Kết hợp:

* URL
* HTML
* Screenshot
* JavaScript

## 3. Explainable AI

AI giải thích vì sao URL nguy hiểm.

## 4. Adversarial robustness

Chống attacker đánh lừa AI.

---

# Roadmap thực hiện

## Phase 1

Reproduce URLNet baseline.

## Phase 2

Train trên dataset mới hơn.

## Phase 3

Tìm limitation:

* zero-day
* adversarial
* bias

## Phase 4

Đề xuất improvement.

---

# Ý tưởng cốt lõi

Blacklist chỉ detect được URL đã biết.
AI giúp phát hiện malicious URLs chưa từng xuất hiện bằng cách học pattern và semantic structure của URL.
