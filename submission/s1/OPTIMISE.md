# S1 · Nhật ký tối ưu pipeline trên một GPU

Môi trường đo: **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (`sm_86`), Driver `617.14`, PyTorch `2.5.1+cu121`, Windows 11 (12 vCPU).  
Nguồn số liệu: `results/s1/bench_*.json` và `results/s1/profile_baseline_summary.json`.

## Bảng tổng hợp các lượt đo

| Tag | Thay đổi chính | Train (img/s) | Epoch (s) | Loss tail | Infer (img/s) | Speed-up Infer | p50 (ms) | p95 (ms) | Cold (s) | Agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | Code gốc (`BATCH=16`, `WORKERS=0`, PIL CPU, fp32) | 820.9 | 12.18 | 1.8519 | 2,642.8 | 1.00× | 2.61 | 4.34 | 0.11 | 1.0000 |
| `workers4` | Đặt `NUM_WORKERS=4` *(không giúp ích)* | 295.1 | 33.88 | 1.8514 | 78.1 | 0.03× | 5.50 | 9.70 | 23.91 | 1.0000 |
| `batch128` | Trả `NUM_WORKERS=0`, tăng `BATCH_SIZE=128`, `INFER_BATCH=256` | 2,127.6 | 4.70 | 1.7014 | 4,519.5 | 1.71× | 21.76 | 21.87 | 0.16 | 1.0000 |
| `gpu_preproc` | Gửi `uint8` + `pin_memory`/`non_blocking`, resize & normalize trên GPU, bỏ `.item()` sync | **2,968.3** | **3.37** | 1.7325 | 10,182.1 | 3.85× | 22.29 | 22.39 | 0.13 | 0.9975 |
| `amp` | Bật fp16 AMP (`autocast` + `GradScaler`), `model.half()` infer, `channels_last`, `cudnn.benchmark=True` | 817.9 | 12.23 | 1.7948 | **20,558.4** | **7.78×** | **9.86** | **11.03** | 0.25 | 0.9985 |

Lượt xuất sang `results/s1.json`: **`amp`** (`X_gpu_img_s = 20,558.4`, `p95 = 11.03 ms`, `T_cold_s = 0.25 s`, `agreement = 0.9985`).

---

## Phân tích chi tiết từng lượt

### 0. `baseline` — Đo và profile trước khi sửa
- **Số đo:** Train `820.9 img/s` (`12.18 s/epoch`, loss `1.8519`); Infer `2,642.8 img/s` (`p50 2.61 ms`, `p95 4.34 ms`, `cold 0.11 s`, `agreement 1.0000`).
- **Profile (`profile_baseline_summary.json`):**
  - `waiting for data`: **13.8 ms/step** (~27%) — `_SingleProcessDataLoaderIter` phải chạy `PIL.Image.fromarray().resize((64, 64))` + `ToTensor()` + `Normalize()` từng ảnh một trên CPU ở tiến trình chính (`NUM_WORKERS=0`).
  - `move + compute`: **36.5 ms/step** (~73%) — `BATCH_SIZE=16` quá nhỏ so với 6 GB VRAM khiến GPU bị thừa tài nguyên và tốn overhead gọi kernel `conv2d`/`batch_norm` hàng trăm lần; tính bằng fp32 chưa dùng Tensor Core; gọi `loss.item()` ép đồng bộ CPU–GPU ở mọi step.

---

### 1. `workers4` — Thay đổi **KHÔNG giúp ích** (làm chậm nặng)
- **Nút thắt nhắm tới:** `waiting for data = 13.8 ms/step` trong profile baseline do `NUM_WORKERS=0` xử lý PIL đơn luồng.
- **Thay đổi:** Tăng `NUM_WORKERS = 4`, giữ nguyên toàn bộ phần còn lại.
- **Số trước / sau:**
  - Train: `820.9` → **`295.1 img/s`** (chậm đi **2.78×**, epoch `12.18 s` → `33.88 s`).
  - Infer: `2,642.8` → **`78.1 img/s`** (chậm đi **33.8×**), `cold` vọt từ `0.11 s` → **`23.91 s`**.
- **Vì sao không giúp ích?** Trên Windows, multiprocessing dùng cơ chế **`spawn`** (không có `fork` copy-on-write như Linux). Mỗi khi khởi tạo vòng lặp `DataLoader` (1 lần ở train và 2 lần ở infer — pass 1 + pass 2), Python phải khởi chạy mới 4 process, import lại `torch`/`torchvision`/`numpy`, và **pickle toàn bộ object `ParcelImages` chứa mảng ảnh ~30 MB** gửi sang cả 4 worker. Với tập dữ liệu nhỏ (10k ảnh, 1 epoch chỉ tốn 12 s ở baseline), chi phí spawn + IPC áp đảo hoàn toàn thời gian tiết kiệm được từ resize song song. → Trả lại `NUM_WORKERS = 0` trước các lượt sau.

---

### 2. `batch128` — Khắc phục batch quá nhỏ
- **Nút thắt nhắm tới:** `move + compute = 36.5 ms/step` với `BATCH_SIZE = 16` quá nhỏ (625 step/epoch), gây nhiều kernel launch nhỏ lẻ và không tận dụng được SM của RTX 3050.
- **Thay đổi:** Trả `NUM_WORKERS = 0`, tăng `BATCH_SIZE = 128` và `INFER_BATCH = 256`.
- **Số trước / sau (so với `baseline`):**
  - Train: `820.9` → **`2,127.6 img/s`** (**2.59×**), epoch giảm từ `12.18 s` → `4.70 s`, `loss_tail_mean` cải thiện từ `1.8519` → `1.7014`.
  - Infer: `2,642.8` → **`4,519.5 img/s`** (**1.71×**), `agreement = 1.0000`.
  - Latency infer: `p95` tăng từ `4.34 ms` → `21.87 ms`.
- **Vì sao?** Batch lớn hơn 8× (train) và 16× (infer) giảm mạnh số lần gọi kernel trên CPU và cho phép GPU xử lý song song nhiều ảnh hơn trong cùng một lần tính toán. Tuy nhiên, batch lớn cũng làm thời gian hoàn thành **một batch** tăng lên (đánh đổi trực tiếp giữa throughput và p95 latency).

---

### 3. `gpu_preproc` — Đưa tiền xử lý lên GPU, truyền `uint8` qua PCIe, bỏ sync `.item()`
- **Nút thắt nhắm tới:** Sau khi tăng batch, CPU vẫn phải gọi `PIL.resize` từng ảnh một và truyền tensor `float32` (64×64×3 × 4 byte) qua PCIe; đồng thời `loss.item()` trong vòng train vẫn buộc CPU chờ GPU ở mỗi step.
- **Thay đổi:**
  - `ParcelImages` giữ nguyên mảng ảnh gốc dạng `uint8` `(3, 32, 32)` (nhỏ hơn **16×** về số byte so với `float32 64×64` sau resize + ép kiểu), bật `pin_memory=True` và `.to(device, non_blocking=True)`.
  - Chuyển chia `255.0`, `F.interpolate(..., size=(64, 64), mode="bilinear", align_corners=False)` và normalize lên GPU theo cả batch.
  - Bỏ `loss.item()` trong vòng lặp (gom `loss.detach()` rồi `.cpu().tolist()` 1 lần cuối epoch) và dùng `opt.zero_grad(set_to_none=True)`.
- **Số trước / sau (so với `batch128`):**
  - Train: `2,127.6` → **`2,968.3 img/s`** (**3.62×** so với baseline, epoch giảm còn `3.37 s`, loss `1.7325`).
  - Infer: `4,519.5` → **`10,182.1 img/s`** (**3.85×** so với baseline, `agreement = 0.9975 ≥ 0.98`).
- **Vì sao?** Loại bỏ hoàn toàn bottleneck PIL đơn luồng trên CPU và giảm mạnh lưu lượng truyền qua bus PCIe, giúp GPU nhận dữ liệu gần như tức thời. Sai khác rất nhỏ trong `agreement` (`0.9975`) đến từ khác biệt làm tròn nhẹ giữa `F.interpolate` trên GPU và `PIL.BILINEAR` trên CPU, vẫn vượt xa ngưỡng 98%.

---

### 4. `amp` — Khai thác fp16 Tensor Core (`sm_86`) + `channels_last`
- **Nút thắt nhắm tới:** Sau `gpu_preproc`, thời gian chủ yếu nằm ở phép tính tích chập `fp32` trên GPU (`p95 = 22.39 ms` cho batch 256). RTX 3050 (`sm_86`) có Tensor Core hỗ trợ fp16 nhanh hơn nhiều lần so với fp32.
- **Thay đổi:** Bật `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` khi train; chuyển model và input sang `float16` khi infer; dùng định dạng bộ nhớ `channels_last` (NHWC) và `torch.backends.cudnn.benchmark = True`.
- **Số trước / sau (so với `gpu_preproc`):**
  - Infer: `10,182.1` → **`20,558.4 img/s`** (**7.78×** so với baseline), `p95` giảm hơn một nửa từ `22.39 ms` → **`11.03 ms`**, `cold = 0.25 s`, `agreement = 0.9985`.
  - Train: `2,968.3` → `817.9 img/s` (`12.23 s`, loss `1.7948`).
- **Vì sao?**
  - Với **inference**, Tensor Core fp16 + `channels_last` tăng gấp đôi throughput và giảm hơn 50% `p95 latency`; chi phí chọn thuật toán cuDNN (`cudnn.benchmark=True`) chỉ xảy ra ở pass 1 (`cold` tăng nhẹ từ `0.13 s → 0.25 s`) nên pass 2 chạy ở tốc độ tối đa.
  - Với **train**, do chỉ đo đúng **1 epoch ngắn** (79 step, có thêm 1 batch cuối bị lẻ kích thước `10000 % 128 = 16`), `cudnn.benchmark = True` tốn ~9–10 giây để thử nghiệm thuật toán cho mọi kích thước conv (cả forward lẫn backward), lấn át thời gian tính thực tế ~2 giây. Đây là minh họa rõ ràng rằng `cudnn.benchmark = True` chỉ có lợi khi chạy nhiều epoch với kích thước batch cố định (`drop_last=True`), không có lợi cho tác vụ train quá ngắn.
