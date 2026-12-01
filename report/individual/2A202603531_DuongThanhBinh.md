# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Dương Thanh Bình
- **MSSV:** 2A202603531 
- **Lớp:**  K5-L3L4-Track2
- **Email:** 26ai.binhdt2@vinuni.edu.vn
- **Link repo bài nộp:** https://github.com/BinhThanh313/K5-L3L4-Track2-DAY17-DuongThanhBinh-2A202603531-GPU-Platform
- **Ngày học Day17 theo lịch lớp:** 01/12/2026
- **Môi trường S1 và laptop S2:** Windows 11 (AMD64, 12 vCPU, Python 3.12.8), chạy chung cả S1 và S2 trên máy local có GPU **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (`sm_86`, Driver `617.14`, PyTorch `2.5.1+cu121`, cuDNN `90100`). Bằng chứng: [results/env.json](../../results/env.json), [results/local.json](../../results/local.json).
- **Nguồn S1:** Toàn bộ số đo thực hiện trực tiếp trên **GPU thật** (`valid: true`), không sử dụng fixture dự phòng.

---

## 2. Tóm tắt cách làm

Bài lab đi qua đầy đủ 5 checkpoint (CP1–CP5) với lịch sử commit theo từng mốc:
1. **CP1 (`78291cb`):** Khai báo MSSV, kiểm tra môi trường GPU (`env.json`), laptop (`local.json`), tải bộ dữ liệu 10k ảnh (`data/cifar10k.npz`).
2. **CP2 — S1 (`cbd3e24` → `f3e71c4`):** Đo baseline và profile trước khi sửa code; phát hiện hai nút thắt (PIL CPU đơn luồng + batch 16 quá nhỏ / fp32 / sync `.item()`). Tối ưu lần lượt từng yếu tố qua 4 tag (`workers4`, `batch128`, `gpu_preproc`, `amp`), giữ lại kết quả âm tính `workers4` để phân tích, rồi export `amp` sang `results/s1.json`.
3. **CP3–CP4 — S2 (`5a13828` → `d23c316` → CP4):** Lưu và commit dự đoán `predictions.yaml` **trước** khi đo matrix; sửa lỗi đệ quy `spawn` trong `demo_spawn.py` và lỗi pickle/async trong `executors.py`; đo đủ 12/12 ô matrix và đường scaling W1 (`n=1,2,4,8`) để fit Amdahl `s ≈ 0.097`; sửa 2 lỗi sharding (`shard.py`) đạt `imbalance = 1.03×`; cài đặt `policy_queue` (`policy.py`) giảm chi phí 47.8× so với `policy_cpu` và export `results/s2.json`.
4. **CP5 — S3:** Thiết kế scale 100× cho hệ thống phân loại ảnh kiện hàng **LogiX-VN** (`10,000 req/s`, SLO `p95 ≤ 150 ms`) dẫn chiếu trực tiếp số đo S1 và S2, kèm 3 file manifest Kubernetes hợp lệ.

---

## 3. Kết quả và bằng chứng

### S1 — Một GPU
- **Tài liệu phân tích:** [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md)
- **Kết quả tổng hợp:** [results/s1.json](../../results/s1.json) (xuất từ tag `amp`: `X_gpu_img_s = 20,558.4`, `p50 = 9.86 ms`, `p95 = 11.03 ms`, `T_cold_s = 0.253 s`, `agreement = 0.9985`).
- **Raw benchmark & profile:**
  - `baseline` (`cbd3e24`): [bench_baseline.json](../../results/s1/bench_baseline.json), [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json) — Train `820.9 img/s` (`12.18 s`, loss `1.8519`), Infer `2,642.8 img/s` (`p95 4.34 ms`, `cold 0.11 s`), profile `13.8 ms` data wait vs `36.5 ms` move+compute.
  - `workers4` (`5c6cbe2`): [bench_workers4.json](../../results/s1/bench_workers4.json) — **thay đổi không giúp ích**: Train giảm còn `295.1 img/s` (`33.88 s`), Infer giảm còn `78.1 img/s` (`cold 23.91 s`) do cơ chế `spawn` trên Windows phải khởi tạo 4 process mới và pickle ~30 MB dataset ở mỗi vòng lặp `DataLoader`.
  - `batch128` (`1298fb1`): [bench_batch128.json](../../results/s1/bench_batch128.json) — Train `2,127.6 img/s` (`2.59×`, loss `1.7014`), Infer `4,519.5 img/s` (`1.71×`, `p95 21.87 ms`).
  - `gpu_preproc` (`f410742`): [bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json) — Train `2,968.3 img/s` (**`3.62×`**), Infer `10,182.1 img/s` (`3.85×`, `agreement 0.9975`).
  - `amp` (`5811176`): [bench_amp.json](../../results/s1/bench_amp.json) — Infer **`20,558.4 img/s` (`7.78×`)**, `p95 11.03 ms`, `agreement 0.9985`.

### S2 — Cụm worker trên laptop
- **Dự đoán ban đầu (commit `5a13828` trước khi đo matrix):** [predictions.yaml](../../submission/s2/predictions.yaml) (`n_workers: 8`, không chỉnh sửa sau khi đo).
- **Phân tích:** [FINDINGS.md](../../submission/s2/FINDINGS.md)
- **Kết quả tổng hợp & raw:** [results/s2.json](../../results/s2.json), gồm:
  - Matrix 12/12 ô: [matrix.json](../../results/s2/matrix.json) (`w1/processes = 2.40×`, `w2/threads = 6.08×` vs `w2/processes = 2.04×`, `w3/threads = 9.22×`, `w3/async = 8.43×`).
  - Đường scaling W1: [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) (`n=1: 1.00×`, `n=2: 1.98×`, `n=4: 3.19×`, `n=8: 4.12×`, fit Amdahl `s ≈ 0.097`).
  - Sharding: [shard.json](../../results/s2/shard.json) (`6,000/6,000` kiện xử lý đúng 1 lần, `0` mất/trùng, `imbalance = 1.03×`).
  - Autoscale (`seed=1978`, `cold_s=0.25 s`): [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) (`p95 = 113.0 s`, `cost = 16,489`) vs [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) (`p95 = 1.0 s`, `cost = 345`, rẻ hơn **47.8×**).

### S3 — Thiết kế scale ứng dụng AI
- **Ứng dụng chọn:** Hệ thống phân loại ảnh kiện hàng **LogiX-VN** (100× quy mô toàn quốc: `10,000 req/s` peak, SLO `p95 ≤ 150 ms`).
- **Tài liệu thiết kế (đủ 8 câu hỏi):** [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md).
- **Manifest Kubernetes (3 file):**
  - [01-gpu-classifier-deployment.yaml](../../submission/s3/manifests/01-gpu-classifier-deployment.yaml) (`Deployment` + `Service` + `PodDisruptionBudget`, `nvidia.com/gpu: 1`, `readinessProbe` chờ load model & warmup).
  - [02-keda-scaledobject.yaml](../../submission/s3/manifests/02-keda-scaledobject.yaml) (KEDA `ScaledObject` theo `queue_depth`, `stabilizationWindowSeconds: 45`).
  - [03-kueue-quota.yaml](../../submission/s3/manifests/03-kueue-quota.yaml) (`ResourceFlavor` + `ClusterQueue` + `LocalQueue` phân chia quota serving/training).

### Bonus (tối đa +10 điểm)
- **GPU local verification ladder (+1):** [LOCAL_GPU_LADDER.md](../../submission/bonus/LOCAL_GPU_LADDER.md) — 5 tầng kiểm chứng trên RTX 3050 6GB local (matmul `4096×4096`: CPU `398.2 ms` → GPU fp32 `31.42 ms` (`12.7×`) → GPU fp16 `9.59 ms` (`41.5×`)).
- **Gloo all-reduce vs công thức Ring (+2):** [gloo_allreduce.py](../../submission/bonus/gloo_allreduce.py), [GLOO_ALLREDUCE.md](../../submission/bonus/GLOO_ALLREDUCE.md), [gloo_allreduce.json](../../results/bonus/gloo_allreduce.json) — đo $B = 1{,}279.4\text{ MB/s}$, so sánh $N=2, 4$ với $S \in \{8, 32, 64\}\text{ MB}$ (`2.75×` so với công thức lý thuyết ở $N=4, 64\text{ MB}$).
- **Ray local sharding so với `multiprocessing` (+1):** [ray_shard.py](../../submission/bonus/ray_shard.py), [RAY_COMPARISON.md](../../submission/bonus/RAY_COMPARISON.md), [ray_shard.json](../../results/bonus/ray_shard.json) — `mp.spawn` `6.80 s` vs Ray warm task `0.98 s` (`6.94×`), `imbalance = 1.03×`, `0` mất/trùng.
- **Thử thách YOLOX-tiny (+6: setup +2 / tối ưu +2 / ONNX +2):** [SETUP-yolox.md](../../submission/yolox/SETUP-yolox.md), [BENCHMARK-yolox.md](../../submission/yolox/BENCHMARK-yolox.md), [bench_yolox.py](../../submission/yolox/bench_yolox.py), [bench_yolox.json](../../results/yolox/bench_yolox.json).

---

## 4. Quyết định kỹ thuật

1. **Chuyển tiền xử lý ảnh sang GPU + gửi `uint8` thay vì tăng `NUM_WORKERS` (`5c6cbe2`, `f410742`):** Trên Windows (`spawn`), tăng `NUM_WORKERS=4` làm chậm nặng (`78 img/s` infer) do overhead tạo process và pickle dataset. Giữ `NUM_WORKERS=0` và đưa resize/normalize lên GPU tăng infer từ `4,519` → `10,182 img/s`.
2. **Dùng `hashlib.blake2b(parcel_id)` cho sharding:** Giải quyết đồng thời 2 lỗi: `hash()` của Python bị random salt giữa các process `spawn` và chia theo mã kho gây lệch tải `2.41×`, đưa về `imbalance = 1.03×`, `0` mất/trùng.
3. **Scale tầng GPU bằng `queue_depth` thay vì CPU:** Thực nghiệm S2 cho thấy worker chờ IO/GPU chỉ dùng tối đa `15%` CPU nên HPA theo CPU đứng yên ở 1 worker (`p95 = 113 s`). Dùng `queue_depth` kèm cửa sổ ổn định `stabilizationWindow` giữ `p95 = 1.0 s` và đạt tỷ lệ chi phí `0.56×–1.09×` so với policy tham chiếu trên cả 6 seed công khai.
4. **Con số sẵn sàng bảo vệ trong vấn đáp:** `replicas_peak = 4` cho tầng `gpu-classifier` trong `submission/s3/design.yaml`.
   - *Nguồn & công thức:* $\lceil \lambda / (X \cdot \rho) \rceil = \lceil 10{,}000 / (4{,}000 \times 0.70) \rceil = \lceil 3.57 \rceil = 4$ replica (4 GPU L4), trong đó $X = 4{,}000\text{ req/s}$ được suy ra bảo thủ (~19.5%) từ throughput thô `20,558 img/s` đo ở S1 (`bench_amp.json`) để đảm bảo online batching `max_batch=64` giữ `p95 ≤ 150 ms`.
   - *Khi điều kiện đầu vào đổi:* Nếu tải đỉnh tăng 50% lên `15,000 req/s` → cần $\lceil 15{,}000 / 2{,}800 \rceil = 6$ replica (nằm đúng trần `maxReplicaCount: 6` của KEDA); nếu tối ưu thêm TensorRT INT8 nâng $X$ lên `7,000 req/s` → chỉ cần $\lceil 10{,}000 / (7{,}000 \times 0.7) \rceil = 3$ replica.

---

## 5. Khó khăn và cách xử lý

1. **Tải `cifar-10-python.tar.gz` từ `cs.toronto.edu` bị đứng ở 6% (`1.92 kB/s`):** Tải file gốc từ mirror Hugging Face vào `data/raw/cifar-10-python.tar.gz`, sau đó chạy lại `python run.py s1 data` để `torchvision` tự xác thực đúng mã băm MD5 chuẩn (`c58f30108f718f92721af3b95e74349a`) và tạo `data/cifar10k.npz` (34.0 MB) mà không chỉnh sửa file FROZEN.
2. **Git báo `detected dubious ownership` trên Windows:** Cấu hình `git config --global --add safe.directory` cho thư mục repo.
3. **Train `amp` chậm lại còn `12.23 s` dù infer tăng vọt lên `20,558 img/s`:** Phân tích nguyên nhân do `cudnn.benchmark = True` tốn thời gian autotuning trên 1 epoch ngắn có batch cuối lẻ kích thước (`10000 % 128 = 16`); ghi nhận rõ nguyên nhân trong `OPTIMISE.md`.

---

## 6. Tự đánh giá

- **Tiến độ (`python run.py status`):** `14/14` mục hoàn tất (CP1–CP5 đầy đủ).
- **Kiểm tra nhất quán S3 (`python run.py s3 check`):** `22/22` kiểm tra đạt ✓.
- **Điểm tự kiểm phần script (`python run.py grade`):** **`67/67`** điểm script ước tính (S1: `25/25`, S2: `30/30`, S3: `12/12`), **không có cảnh báo thay đổi file FROZEN**. *(Lưu ý: ngưỡng speed-up S1 đang ở trạng thái chưa hiệu chuẩn và `67/67` chỉ là ước tính phần script; phần 33 điểm TA chấm và vấn đáp 2 phút chưa tính trong con số này.)*
- **Sử dụng công cụ AI:** Có sử dụng trợ lý AI (Antigravity) để đọc hiểu yêu cầu đề bài, giải thích lỗi (`spawn`, pickle, `cudnn.benchmark`), gợi ý hướng tối ưu code và cấu trúc tài liệu/manifest. Toàn bộ các lệnh đo (`check env`, `check local`, `s1 bench`, `s1 profile`, `s2 matrix`, `s2 scale`, `s2 shard`, `s2 autoscale`, `s3 check`, `grade`) đều được tự chạy, tự kiểm chứng số liệu thật trên máy cá nhân và đối chiếu lại trước khi commit.

---

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn trong repo đề bài (`docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`, `docs/setup.md`).
- PyTorch AMP & Channels Last Documentation: https://pytorch.org/docs/stable/amp.html
- Python `multiprocessing` (`spawn` start method) & `asyncio.Semaphore`: https://docs.python.org/3/library/multiprocessing.html
- KEDA Prometheus Scaler & Kueue Documentation: https://keda.sh/docs/ , https://kueue.sigs.k8s.io/docs/
- Mirror tải nhanh dữ liệu CIFAR-10 (đã kiểm chứng MD5 bởi `torchvision`): https://huggingface.co/datasets/liangnanying/cifar-10-python
