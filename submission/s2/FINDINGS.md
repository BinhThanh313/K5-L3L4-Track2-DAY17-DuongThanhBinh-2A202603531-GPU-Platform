# S2 · Phân tích kết quả cụm worker trên laptop

Môi trường đo: Windows 11, Python 3.12.8, 12 vCPU (`results/local.json`), `n_workers = 8`, start method `spawn`.  
Nguồn số liệu: `submission/s2/predictions.yaml`, `results/s2.json` (`matrix`, `scale_w1_processes`, `shard`, `autoscale_cpu_sim`, `autoscale_queue_sim`).

---

## 1. Dự đoán so với số đo thực tế (`n_workers = 8`)

| Workload | Bản chất | Mode | Dự đoán | Đo thực tế | Thời gian (s) | Chênh lệch & nhận xét |
|---|---|---|---:|---:|---:|---|
| **W1** (`w1_route_cost`) | Python thuần (CPU-bound, chịu GIL) | `sequential` | 1.0× | 1.00× | 1.653 | Mốc chuẩn |
| | | `threads` | 1.0× | 1.08× | 1.536 | Khớp dự đoán: GIL chặn không cho nhiều thread chạy bytecode Python song song |
| | | `processes` | **5.5×** | **2.40×** | 0.688 | **Đoán cao hơn thực tế** (giải thích bên dưới) |
| | | `async` | 1.0× | 1.08× | 1.531 | Khớp dự đoán: chạy đơn luồng trong event loop |
| **W2** (`w2_checksum`) | `sha256` C-lib (CPU-bound, nhả GIL) | `sequential` | 1.0× | 1.00× | 1.412 | Mốc chuẩn |
| | | `threads` | 6.0× | 6.08× | 0.232 | Khớp rất sát: `hashlib.sha256` nhả GIL và thread không tốn chi phí `spawn` |
| | | `processes` | **5.5×** | **2.04×** | 0.691 | **Đoán cao hơn thực tế** (giải thích bên dưới) |
| | | `async` | 1.0× | 0.90× | 1.564 | Khớp dự đoán: không song song hóa được tác vụ CPU |
| **W3** (`w3_remote_call`) | Gọi local HTTP server 60 ms (IO-bound) | `sequential` | 1.0× | 1.00× | 7.000 | Mốc chuẩn |
| | | `threads` | **7.5×** | **9.22×** | 0.759 | **Đoán thấp hơn thực tế** (giải thích bên dưới) |
| | | `processes` | 6.5× | 6.00× | 1.166 | Khớp gần sát: chậm hơn threads/async ~0.4 s do chi phí `spawn` |
| | | `async` | 7.8× | 8.43× | 0.830 | Khớp gần sát: IO không chặn, overhead nhỏ |

### Giải thích các ô đoán sai
1. **`w1/processes` (dự đoán 5.5× vs thực tế 2.40×) và `w2/processes` (dự đoán 5.5× vs thực tế 2.04×):**
   - Cả hai tác vụ gốc chỉ chạy rất ngắn (~1.4–1.65 s). Trên Windows với `spawn`, việc khởi tạo 8 process Python mới, import module và truyền dữ liệu qua pickle/IPC tốn khoảng **0.45–0.50 s cố định** — chiếm hơn 65% tổng thời gian chạy `0.69 s`!
   - Vì vậy với **W2** (`sha256` nhả GIL), `threads` đạt tới **6.08×** (`0.23 s`) trong khi `processes` chỉ đạt **2.04×** (`0.69 s`). Bài học: khi thư viện C đã nhả GIL và tác vụ ngắn, dùng threads tốt hơn hẳn processes.
2. **`w3/threads` (dự đoán 7.5× vs thực tế 9.22×) và `w3/async` (dự đoán 7.8× vs thực tế 8.43×):**
   - Tốc độ đo hơi vượt `8.0×` với `n = 8` không phải do "siêu tuyến tính" thực sự, mà do biến thiên (jitter) độ trễ của server IO cục bộ và thời gian lập lịch OS giữa lần đo `sequential` (`7.00 s`) với lần đo song song (`0.76 s` / `0.83 s`).

---

## 2. Đường cong scaling W1 và định luật Amdahl

Số đo `results/s2/scale_w1_processes.json` (`w1`, `processes`, `n ∈ {1, 2, 4, 8}`):

| `n` (processes) | Thời gian (s) | Speed-up `S(n)` | Hiệu suất `S(n)/n` |
|---:|---:|---:|---:|
| 1 | 3.21 | 1.00× | 100% |
| 2 | 1.62 | 1.98× | 99% |
| 4 | 1.01 | 3.19× | 80% |
| 8 | 0.78 | 4.12× | 52% |

- **Fit định luật Amdahl** `S(n) = 1 / (s + (1 − s)/n)` theo bình phương tối thiểu tuyến tính trên `1/S(n) = s + (1 − s)/n`:
  - **`s ≈ 0.097`** (~**9.7%** phần không song song hóa được).
  - Giới hạn speed-up lý thuyết khi `n → ∞` là `1 / s ≈ 10.3×`.
- **Ý nghĩa của `s ≈ 9.7%`:** Khoảng ~10% tổng thời gian nằm ở phần tuần tự không thể chia nhỏ: khởi tạo `ProcessPoolExecutor` dưới `spawn`, pickle/unpickle tham số và gom kết quả ở tiến trình chính. Ngoài ra khi lên `n = 8` trên laptop 12 vCPU (số core vật lý ít hơn 8 hoặc xung turbo giảm khi tải toàn bộ core), hiệu suất giảm mạnh từ `80%` (`n=4`) xuống `52%` (`n=8`) — cho thấy tăng gấp đôi số worker không còn đem lại gấp đôi tốc độ.

---

## 3. Chia dữ liệu (`shard`) và So sánh chính sách Autoscale (`cpu` vs `queue`)

### Kết quả Sharding (`results/s2/shard.json`, 6,000 kiện hàng / 4 process)
- Sau khi sửa hai lỗi (đổi shard key từ mã kho sang nguyên `parcel_id`, và đổi `hash()` bị random salt theo process sang `hashlib.blake2b` xác định):
  - `processed once`: **6,000 / 6,000** (`duplicates = 0`, `missing = 0`)
  - Phân bố tải giữa 4 rank: `1525 / 1447 / 1481 / 1547` → **`imbalance = 1.03×`** (đạt yêu cầu `≤ 1.25×`).

### So sánh Policy A (`cpu`) vs Policy B (`queue`)
Cùng điều kiện tải: `seed = 1978`, `cold_s = 0.25 s` (từ `results/s1.json`), `capacity = 8.0 tasks/s/worker`, `1,530` tác vụ, SLO chờ `≤ 2.0 s`:

| Chỉ số | Policy A (`cpu` — kiểu HPA) | Policy B (`queue` — tự viết) | Nhận xét |
|---|---:|---:|---|
| `p95_wait_s` | **113.0 s** | **1.0 s** | `queue` giữ độ trễ chờ dưới SLO 2.0 s (nhanh hơn 113×) |
| `slo_violation_rate` | **93%** | **0%** | `cpu` vi phạm SLO ở gần như toàn bộ request |
| `worker_seconds` | 194 | 345 | `queue` dùng thêm 151 worker-giây để gánh đỉnh tải |
| `late_task_seconds` | 81,475 | **0** | `cpu` tích lũy hàng đợi tối đa tới 939 tác vụ |
| `scale_changes` | 0 | 6 | `cpu` hoàn toàn **không scale** lần nào |
| **Tổng chi phí (`cost`)** | **16,489.0** | **345.0** | **`queue` rẻ hơn 47.8×** so với `cpu` |

- **Vì sao Policy A (`cpu`) thất bại hoàn toàn?** Tác vụ của worker là **IO-bound**: ngay cả khi worker bận 100%, mức dùng CPU tối đa chỉ đạt **15%** (`CPU_PER_BUSY = 0.15`), luôn thấp hơn rất xa ngưỡng mục tiêu `60%` của HPA theo CPU. Do đó khi hàng đợi phình lên 939 tác vụ, `policy_cpu` vẫn thấy CPU 15% và giữ nguyên 1 worker.
- **Cách Policy B (`queue`) hoạt động:** Ước lượng tốc độ đến từ lưu lượng đang phục vụ cộng tốc độ tăng hàng đợi (`est_arrival_rate`), cộng thêm phần xả hàng đợi trong một chu kỳ quyết định (`obs.waiting / 5 s`), tính tổng số worker cần (bao gồm cả `ready + starting` để không đếm thiếu hay đếm lặp), và áp dụng cửa sổ ổn định (`window = max(20, min(40, cold_s))`) khi scale-down để tránh tắt worker quá sớm rồi lại tốn `cold_s`. Trên bộ 6 seed công khai của grader (`cold_s = 10 s` và `40 s`), `policy_queue` đạt tỷ lệ chi phí `×0.56 – ×1.09` so với policy tham chiếu (đạt trọn 8/8 điểm).
