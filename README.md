# swlm-lab

Mô phỏng cơ chế codebook lượng tử hoá activation có trọng số theo scale,
cảm hứng từ *Scale-Weighted Lloyd-Max Activation Codebooks for Low-Bit
LLM Quantization* ([arXiv:2612.18502](https://arxiv.org/abs/2612.18502),
nộp 11/12/2026). Bài báo: các phương pháp rotation kiểu QuaRot rải
outlier ra mọi kênh rồi lượng tử hoá activation đã xoay lên lưới đều;
codebook phi tuyến học bằng Lloyd-Max có thể giảm lỗi, nhưng bản
Lloyd-Max không trọng số có thể tệ hơn cả lưới đều, vì dưới lượng tử
hoá per-token, lỗi tái tạo của mỗi giá trị chuẩn hoá phải nhân với
bình phương scale của token chứa nó — điều mà mục tiêu không trọng số
bỏ qua. SW-LM tối ưu đúng mục tiêu có trọng số đó, vòng lặp bắt đầu từ
lưới đều nên không bao giờ tăng lỗi tái tạo; SW-LM-INT8 ép các mức lên
lưới số nguyên 8-bit và tìm codebook tối ưu chính xác bằng quy hoạch
động. Trên 4 LLM, SW-LM hạ perplexity của QuaRot ở mọi cấu hình, lợi
nhất ở activation 3-bit.

Đây là mô hình đồ chơi (numpy, không model thật), không tái lập số liệu
benchmark của bài báo. Activation tổng hợp: Gaussian nền + kênh outlier
(2% kênh ×30 mặc định) + biên độ per-token log-normal, xoay bằng
Hadamard Sylvester chuẩn hoá chính xác, scale per-token s_t = max|x|
(u = x/s_t ∈ [−1, 1]), codebook dùng chung 2^bit mức. Bốn codebook so
sánh trên tập eval held-out: lưới đều, Lloyd-Max không trọng số,
SW-LM, SW-LM-INT8 (DP chính xác trên lưới k/127), cộng bản SW-LM làm
tròn lên lưới INT8 để tách giá của ràng buộc lưới khỏi giá của tối ưu
cục bộ. Một generator hỗn hợp kiểm soát riêng cho phép bật/tắt tương
quan giữa scale của token và hình dạng phân phối đã chuẩn hoá — chính
tương quan này quyết định trọng số s_t² có quan trọng hay không: nếu
hình dạng chuẩn hoá độc lập với scale, hai mục tiêu có/không trọng số
có cùng nghiệm tối ưu (kiểm chứng bằng test).

## Phát hiện chính

- **Sau rotation "lý tưởng", lợi thế SW-LM gần như biến mất.** Với
  outlier cố định ×30 trên 2% kênh, 3-bit: Lloyd-Max 0,881× MSE lưới
  đều, SW-LM 0,879× — chênh 0,3% tương đối; 4-bit SW-LM còn thua nhẹ
  trên eval (0,923 so 0,922). Rotation rải outlier đều mọi token nên
  scale gần như không còn tương quan với hình dạng chuẩn hoá, và trọng
  số s_t² không đổi nghiệm bao nhiêu. Toàn bộ câu chuyện SW-LM sống
  hay chết theo độ mạnh tương quan scale–hình dạng còn sót lại sau
  rotation trong activation thật.
- **Bật tương quan lên, Lloyd-Max không trọng số sụp đúng như bài báo
  mô tả.** Khi biên độ kênh outlier dao động theo token (log-normal,
  spread 1,0): Lloyd-Max 1,138× lưới đều — tệ hơn lưới đều 14% — trong
  khi SW-LM 0,955×. Spread 1,5: 1,008× so 0,450×; spread 2,0: 0,565×
  so 0,071× (token outlier cực lớn có hình dạng chuẩn hoá gần như mẫu
  Hadamard phẳng xác định, SW-LM đặt mức đúng vào đó). Hỗn hợp kiểm
  soát cho cùng bức tranh sạch hơn: token lớn gấp 5 lần chiếm 10% số
  token thì Lloyd-Max 1,199×, SW-LM 0,726×; gấp 10 lần: 1,247× so
  0,599×.
- **Vòng lặp Lloyd-Max không trọng số chủ động làm hại.** Chấm các
  vòng lặp của nó bằng mục tiêu có trọng số thật (hỗn hợp ×5, 3-bit):
  bắt đầu 0,00522 (lưới đều), vòng 1 cải thiện 0,00480, rồi tăng dần
  0,00501 ở vòng 5, 0,00606 khi hội tụ — tệ hơn điểm xuất phát 16%.
  SW-LM giảm đơn điệu 0,00522 → 0,00374. Bảo đảm "không bao giờ tăng
  lỗi" của bài báo là thật nhưng chỉ trên mục tiêu calibration (xem
  dưới).
- **Biên độ token thuần tuý không tạo lợi thế — nó tạo rủi ro.** Tăng
  spread biên độ per-token (không đổi hình dạng) từ 0 → 1: SW-LM ≈
  Lloyd-Max như lý thuyết dự đoán. Nhưng spread 2,0: SW-LM 0,988× so
  Lloyd-Max 0,828× trên eval — trọng số s_t² dồn gần hết khối lượng
  vào vài token khổng lồ, cỡ mẫu hiệu dụng sụp, codebook overfit
  calibration. Cùng cơ chế ở calibration nhỏ: với tương quan mạnh
  (spread 1,0), SW-LM cần ~1000 token calibration mới xuống dưới lưới
  đều (50 token: 1,063×; 200: 1,075×; 1000: 0,992×; 3000: 0,984×),
  trong khi Lloyd-Max ở mọi cỡ đều tệ hơn lưới đều (1,15–1,26×).
- **Lệch phân phối calibration là điểm yếu lớn nhất của mọi codebook
  học được, SW-LM không ngoại lệ.** Calibrate ở spread 0 rồi eval ở
  spread 1,5: mọi codebook tệ gấp 2,6–2,9× lưới đều. Chiều ngược lại
  (calibrate spread 1,5, eval spread 0): SW-LM 1,359×, SW-LM-INT8
  1,674×, Lloyd-Max 1,034× — codebook càng chuyên hoá cho token lớn
  càng phạt nặng khi tương quan biến mất. Lệch độ lớn outlier thuần
  tuý (×10 ↔ ×30) thì hiền hơn nhiều (0,80–0,97×).
- **DP INT8 thắng cả Lloyd-Max không ràng buộc khi Lloyd-Max kẹt cực
  trị địa phương.** Ở spread 1,5, 4-bit: SW-LM-INT8 0,508× so SW-LM
  0,541× và bản làm tròn 0,546× — ràng buộc lưới INT8 gần như miễn
  phí, còn tối ưu toàn cục của DP đáng giá 6–7%. Ở 2–3-bit ba bản
  chênh nhau <1%. DP ở đây chính xác thật: thống kê đủ theo bin
  (Σw, Σwu, Σwu²) làm chi phí nhóm liên tục chính xác, kiểm chứng
  bằng brute-force trên lưới con.
- **Định nghĩa scale quan trọng hơn codebook ở số tuyệt đối.** 3-bit,
  spread 1,0: scale max cho MSE tuyệt đối của SW-LM ≈ 2,63; scale
  percentile 99,9 gần như vậy (≈2,61); scale RMS×3 cho tỉ số đẹp hơn
  (0,361× lưới đều của chính nó) nhưng MSE tuyệt đối ≈ 3,11 — tệ hơn
  18%. So tỉ số tương đối giữa các định nghĩa scale là so sánh sai.
- **Ít kênh thì tương quan qua max mạnh hơn.** 3-bit mặc định:
  D=64 SW-LM 0,803× so Lloyd-Max 0,885× (lợi thế 9%); D=256 chênh
  0,1%; D=1024 không chênh. Scale = max trên ít kênh "nhìn thấy"
  hình dạng token rõ hơn; mô hình càng rộng, max càng ổn định và
  tương quan càng loãng — một lý do nữa để kỳ vọng lợi thế SW-LM
  trên LLM thật đến từ cấu trúc token (loại token, vị trí, lớp) chứ
  không phải từ chính phép max.
- **Downstream tuyến tính giữ nguyên thứ hạng và gần nguyên chênh
  lệch.** y = xW, spread 1,0: 3-bit rel-MSE lưới đều 0,0106,
  Lloyd-Max 0,0123 (vẫn tệ hơn lưới đều 16%), SW-LM 0,0101; cosine
  0,9947 / 0,9943 / 0,9950. Lỗi activation giảm 16% tương đối
  (Lloyd-Max → SW-LM) còn ~18% ở đầu ra lớp ngẫu nhiên — W đẳng hướng
  không lọc được phần lỗi nào đáng kể, nên lợi/hại của codebook
  truyền thẳng xuống lớp sau.

## Chạy

```bash
python -m unittest discover -s tests   # 20 test
python benchmarks/bench_swlm.py        # 12 bảng, ~40 giây
```

## Cấu trúc

- `swlm_lab/core.py` — Hadamard rotation, generator activation/hỗn hợp,
  scale per-token, Lloyd-Max có/không trọng số (histogram thống kê đủ),
  DP INT8 chính xác, pipeline fit/eval.
- `tests/test_core.py` — bất biến rotation, đồng nhất thức phân rã lỗi
  s_t²(u−c)², đơn điệu vòng lặp, bảo đảm không tệ hơn lưới đều trên
  calibration, Lloyd-Max tệ hơn lưới đều trên hỗn hợp, không tương
  quan thì không chênh, DP trên lưới + brute-force.
- `benchmarks/bench_swlm.py` — 12 bảng: bit, độ lớn outlier, tương
  quan scale–hình dạng, biên độ thuần, hỗn hợp kiểm soát, vết vòng
  lặp, cỡ calibration, lệch phân phối, INT8 DP, định nghĩa scale,
  downstream tuyến tính, số kênh.

## Giới hạn

Activation tổng hợp Gaussian + outlier kênh, không phải activation
LLM thật; rotation Hadamard cố định thay vì QuaRot học được; scale
per-token đối xứng, không zero-point, không group theo kênh; codebook
dùng chung mọi lớp/token; không mô phỏng trọng số lượng tử hoá hay
tương tác với KV cache. Số liệu là của mô hình đồ chơi này, dùng để
kiểm tra cơ chế và các trường hợp biên, không phải dự đoán perplexity.

## English summary

Toy numpy simulation of scale-weighted Lloyd-Max activation codebooks
(arXiv:2612.18502): Hadamard-rotated synthetic activations with channel
outliers, per-token max scales, and four codebooks (uniform, unweighted
Lloyd-Max, SW-LM, exact-DP SW-LM-INT8) compared on held-out data. The
SW-LM advantage lives and dies with scale–shape coupling: after an
ideal rotation with fixed outliers it shrinks to ~0.3% relative, but
when outlier amplitude varies per token the unweighted codebook falls
14–25% *below* the uniform grid while SW-LM cuts MSE by up to 93%.
Unweighted Lloyd-Max iterations actively increase the true weighted
error (+16% by convergence). Caveats the guarantee does not cover:
pure amplitude spread collapses the effective sample size (SW-LM loses
to Lloyd-Max at spread 2), small calibration sets, and calibration/eval
coupling shift (up to 2.9× worse than uniform). The exact INT8 DP can
beat unconstrained Lloyd-Max by 6–7% at 4 bits by escaping local optima.
