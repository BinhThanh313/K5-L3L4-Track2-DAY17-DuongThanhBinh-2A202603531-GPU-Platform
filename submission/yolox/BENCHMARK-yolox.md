# Bonus YOLOX (+4: Tối ưu +2 & ONNX GPU +2) · Benchmark & Phân tích nút thắt

- **Code tái lập:** [bench_yolox.py](bench_yolox.py)
- **Hướng dẫn dựng môi trường:** [SETUP-yolox.md](SETUP-yolox.md)
- **Kết quả raw:** [results/yolox/bench_yolox.json](../../results/yolox/bench_yolox.json)
- **Môi trường:** NVIDIA GeForce RTX 3050 6GB (`sm_86`), PyTorch `2.5.1+cu121`, ONNX Runtime GPU `1.20.2` (`CUDAExecutionProvider`), ảnh đầu vào `416×416` (`assets/dog.jpg`), 10 lượt warmup + 30 lượt đo có `torch.cuda.synchronize()`, lấy median.

---

## 1. Phân tích vị trí nút thắt (End-to-End breakdown, batch = 1)

| Giai đoạn | Nơi chạy | Thời gian median (ms) | Tỷ trọng (ở `b=1` fp32) |
|---|---|---:|---:|
| Tiền xử lý ảnh (`ValTransform` OpenCV resize + pad) | **CPU** | `1.609 ms` | 13.7% |
| Forward model YOLOX-tiny (`fp32`) | **GPU** | `9.170 ms` | 78.2% |
| Hậu xử lý & NMS (`postprocess`) | **CPU** | `0.954 ms` | 8.1% |
| **Tổng 1 ảnh (baseline)** | CPU + GPU | **`11.733 ms`** | 100% |

**Nhận xét nút thắt:** Ở baseline `batch=1 fp32`, GPU forward chiếm 78.2%. Tuy nhiên, sau khi tối ưu GPU forward xuống còn **`1.49 ms/ảnh`** (`672.8 img/s` ở `batch16_fp16_nhwc`), phần **tiền xử lý OpenCV + NMS chạy trên CPU (`1.609 + 0.954 = 2.563 ms/ảnh`)** trở thành **nút thắt mới chiếm tới 63% thời gian end-to-end** — đúng nguyên tắc Amdahl rằng tăng tốc GPU không thể vượt qua phần tuần tự trên CPU nếu không đưa tiền xử lý/NMS lên GPU hoặc pipeline song song nhiều luồng CPU.

---

## 2. Kết quả tối ưu Inference trên PyTorch GPU (+2 điểm)

| Cấu hình | Batch | Median (ms) | p95 (ms) | Throughput (img/s) | Speed-up | `max_abs_diff` vs fp32 |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_fp32_b1` | 1 | 9.848 | 13.265 | **101.5** | 1.00× | 0 |
| `batch16_fp32` | 16 | 47.138 | 47.588 | **339.4** | **3.34×** | 0 |
| `batch16_fp16` | 16 | 28.371 | 29.178 | **564.0** | **5.56×** | 5.055 *(background anchor)* |
| `batch16_fp16_nhwc` (`channels_last` + `cudnn.benchmark`) | 16 | 23.782 | 24.499 | **672.8** | **6.63×** | 4.805 *(background anchor)* |

- Tăng batch từ `1 → 16` tăng throughput **3.34×** nhờ giảm overhead launch kernel trên hàng chục lớp Conv nhỏ của CSPDarknet + PAFPN.
- Chuyển sang `fp16` kích hoạt Tensor Core Ampere (`sm_86`) nâng lên **5.56×**, và thêm `channels_last` (NHWC) giảm chi phí chuyển layout nội bộ của cuDNN, đạt **`672.8 img/s` (6.63×)**!

---

## 3. Export ONNX và chạy trên ONNX Runtime GPU (+2 điểm)

Export từ PyTorch bằng `torch.onnx.export(..., opset_version=17)` với dynamic batch axis tạo file `data/yolox/yolox_tiny.onnx` (`20.29 MB`), chạy trên `onnxruntime-gpu 1.20.2` (`CUDAExecutionProvider`):

| Cấu hình ONNX Runtime (`CUDAExecutionProvider`) | Batch | Median (ms) | p95 (ms) | Throughput (img/s) | So với PyTorch fp32 cùng batch | `mean_abs_diff` |
|---|---:|---:|---:|---:|---:|---:|
| `onnx_b1` (fp32) | 1 | **6.994** | 7.688 | **143.0** | **1.41× nhanh hơn** PyTorch fp32 b1 (`101.5`) | `0.0033` |
| `onnx_b16` (fp32) | 16 | 57.995 | 59.304 | **275.9** | 0.81× (bao gồm copy NumPy H2D/D2H mỗi lần `sess.run`) | `0.0025` |

### Kiểm chứng độ lệch output (PyTorch fp32 vs ONNX Runtime GPU trên `dog.jpg`)

| Đối tượng phát hiện | PyTorch fp32 (score · box `[x1, y1, x2, y2]`) | ONNX Runtime GPU (score · box `[x1, y1, x2, y2]`) | Sai lệch |
|---|---|---|---|
| `bicycle` | `0.8871` · `[124.3, 130.3, 560.6, 418.7]` | `0.8876` · `[124.3, 130.3, 560.6, 418.7]` | **0.0 px**, `Δscore = 0.0005` |
| `car` | `0.6985` · `[470.5, 81.3, 688.3, 169.4]` | `0.6979` · `[470.5, 81.3, 688.3, 169.4]` | **0.0 px**, `Δscore = 0.0006` |
| `cat` | `0.5553` · `[131.0, 218.1, 310.1, 540.5]` | `0.5555` · `[131.0, 218.0, 310.1, 540.5]` | **0.1 px**, `Δscore = 0.0002` |

- **Giải thích `max_abs_diff ≈ 5.09` vs `mean_abs_diff = 0.0033`:** Các giá trị tọa độ sau decode của YOLOX gồm `exp(w) * stride` trên toàn bộ 3,549 anchor (trong đó phần lớn là nền có `objectness ≈ 0`); sai số dấu phẩy động rất nhỏ trước hàm `exp()` trên anchor nền bị khuếch đại lên vài pixel nhưng bị lọc bỏ hoàn toàn sau ngưỡng tin cậy. Trên toàn bộ các đối tượng thực sự phát hiện được, kết quả ONNX **khớp gần như tuyệt đối (≤ 0.1 px, 100% cùng nhãn)** so với PyTorch!
- **Tại sao `onnx_b1` nhanh hơn 1.41× nhưng `onnx_b16` chậm hơn PyTorch `batch16_fp32`?** Ở `batch=1`, graph fusion của ONNX Runtime cắt mạnh overhead gọi kernel Python/PyTorch (`9.85 ms → 6.99 ms`). Còn ở `batch=16`, `sess.run` nhận mảng NumPy trên CPU nên phải tốn thêm thời gian truyền `16 × 3 × 416 × 416 × 4B ≈ 33 MB` qua PCIe ở mỗi vòng lặp (trong khi `bench_torch` đo tensor đã nằm sẵn trên GPU); dùng `IOBinding` của ONNX Runtime sẽ loại bỏ overhead copy này.
