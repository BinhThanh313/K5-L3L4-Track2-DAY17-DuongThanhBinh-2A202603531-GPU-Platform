# Thiết kế Scale 100× · Hệ thống phân loại ảnh kiện hàng LogiX-VN

Tài liệu trả lời đầy đủ 8 câu hỏi thiết kế cho hệ thống phân loại ảnh kiện hàng bằng ResNet-18 khi mở rộng từ 1 trạm phân loại lên **100× tải toàn quốc**. Mọi con số đều khớp với [design.yaml](design.yaml) và dẫn chiếu trực tiếp số đo từ `results/s1.json` và `results/s2.json`.

---

## 1. Ứng dụng và tải

- **Người dùng & luồng xử lý:** Camera công nghiệp tại các băng chuyền phân loại của LogiX-VN chụp ảnh kiện hàng (`uint8` nén/raw crop) và gửi qua HTTP/gRPC. Mỗi request đi qua 3 bước:
  1. `api-gateway`: nhận ảnh, xác thực thiết bị camera, định tuyến theo `parcel_id` (blake2b sharding) và đẩy vào hàng đợi inference.
  2. `gpu-classifier`: tiền xử lý `uint8 → 64×64` trên GPU, chạy ResNet-18 fp16 + `channels_last` theo dynamic batching (`max_batch_size=64`, `max_queue_delay=15 ms`) trả về nhãn kiện hàng.
  3. `route-postproc`: ánh xạ nhãn + metadata đơn hàng thành cửa chia băng chuyền (chute ID), gửi tín hiệu điều khiển cần gạt và ghi log.
- **Giả định tải & lý do tin cậy:**
  - 1 trạm hiện tại: 10 băng chuyền × 10 kiện/giây = `100 req/s`.
  - **100× quy mô toàn quốc (100 trạm giờ cao điểm sale 11.11 / Tết):**
    - $\lambda_{\text{peak}} = \mathbf{10{,}000\text{ req/s}}$
    - Tỷ lệ đỉnh/trung bình `peak_to_avg = 4.0` → tải trung bình ngày $\approx 2{,}500\text{ req/s}$ (~216 triệu kiện/ngày).
    - **SLO:** `p95 ≤ 150 ms`. Lý do vật lý: băng chuyền chạy `1.5 m/s`, khoảng cách từ camera đến cần gạt phân loại là `30 cm` (`200 ms` thời gian di chuyển); giữ `p95 ≤ 150 ms` chừa `50 ms` biên an toàn cho cơ khí cần gạt.
  - **Kịch bản khi giả định sai (tải vọt 1.5× lên 15,000 req/s):** KEDA cho phép `maxReplicaCount: 6` (tối đa `24,000 req/s` thô, `16,800 req/s` ở 70% tải), đồng thời áp dụng deadline shedding (> 120 ms đẩy sang máng thủ công) để không làm tắc toàn bộ băng chuyền.

---

## 2. Nút thắt nằm ở đâu, và bằng chứng từ S1 & S2

| Tầng | Loại nút thắt | Bằng chứng từ S1 & S2 | Quyết định kiến trúc |
|---|---|---|---|
| `api-gateway` | **IO-bound** | **S2 (`w3/async = 8.43×`, `w3/threads = 9.22×`):** tác vụ chờ mạng scale gần tuyến tính với `async`, chi phí bộ nhớ/spawn thấp nhất | Dùng async event loop (`uvicorn`/gRPC async), không dùng process pool cho IO |
| `gpu-classifier` | **GPU-bound** (sau khi loại bỏ bottleneck CPU) | **S1 (`bench_amp.json`, `results/s1.json`):** baseline bị nghẽn PIL trên CPU (`13.8 ms` data wait) và batch nhỏ (`2,643 img/s`). Sau khi gửi `uint8` + resize trên GPU + fp16 Tensor Core (`channels_last`), throughput đạt **`20,558.4 img/s`** (7.78×), `p95 = 11.03 ms`, `T_cold_s = 0.253 s` | Bắt buộc đẩy tiền xử lý ảnh lên GPU + fp16 dynamic batching; dùng `X_gpu_serving = 4,000 req/s` (mức bảo thủ ~19.5% công suất offline để giữ `p95 ≈ 25 ms` với batch 64) |
| `route-postproc` | **CPU-bound (Python)** | **S2 (`scale_w1_processes.json`):** Python thuần bị GIL chặn (`threads = 1.08×`), dùng `processes` có hệ số Amdahl **`s ≈ 0.097`**, hiệu suất đạt `80%` ở `n=4` nhưng tụt xuống `52%` ở `n=8` | Giới hạn mỗi pod chạy **4 worker process** (điểm ngọt 80% hiệu suất), sau đó scale ngang theo số pod |
| Autoscale signal | **Hàng đợi, KHÔNG dùng CPU** | **S2 (`results/s2.json`):** với workload IO/GPU-wait, HPA theo CPU giữ nguyên 1 worker vì CPU chỉ đạt 15% → **`cpu_policy_p95_wait_s = 113.0 s`** (`cost = 16,489`). Policy theo hàng đợi giảm xuống **`queue_policy_p95_wait_s = 1.0 s`** (`cost = 345`, rẻ hơn 47.8×) | Scale `gpu-classifier` bằng **`queue_depth`** qua KEDA, tuyệt đối không scale bằng CPU |

---

## 3. Sizing (công thức khớp `design.yaml`)

Áp dụng cho từng tầng với $\lambda = 10{,}000\text{ req/s}$, `load_share = 1.0`, hệ số sử dụng mục tiêu $\rho = 0.70$:
$$\text{replicas}_{\text{peak}} = \left\lceil \frac{\lambda \cdot \text{share}}{X \cdot \rho} \right\rceil, \qquad L = \lambda \cdot W$$

| Tầng | $X$ (req/s/replica) | $\rho$ | `replicas_peak` | `replicas_min` | $W$ (s) | In-flight $L = \lambda W$ | $T_{\text{cold}}$ (s) | Headroom $\lambda \cdot T_{\text{cold}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `api-gateway` | 1,250 | 0.70 | $\lceil 10000 / 875 \rceil = \mathbf{12}$ | 3 | 0.015 | **150.0** | 5.0 | 50,000 req |
| `gpu-classifier` | 4,000 | 0.70 | $\lceil 10000 / 2800 \rceil = \mathbf{4}$ | 2 | 0.025 | **250.0** | 25.0 *(pod)* / 0.253 *(model load S1)* | 250,000 req *(pod)* / 2,533 req *(in-proc)* |
| `route-postproc` | 2,000 | 0.70 | $\lceil 10000 / 1400 \rceil = \mathbf{8}$ | 2 | 0.010 | **100.0** | 8.0 | 80,000 req |

- **Tổng độ trễ end-to-end ước tính:** `15 ms (gateway) + 25 ms (GPU infer + dynamic batch wait) + 10 ms (postproc) + ~20 ms (mạng nội bộ) = ~70 ms` (còn dư hơn 50% biên an toàn so với SLO `p95 ≤ 150 ms`).
- **Xử lý headroom cold start:** Vì $T_{\text{cold}}$ cấp pod Kubernetes (~25 s: schedule + kéo/khởi động container + nạp CUDA context + load weight + warmup) lớn hơn nhiều so với `0.253 s` nạp weight nội bộ đo ở S1, nếu đợi đến khi đầy mới scale thì 25 s sẽ tích lũy rất nhiều request. Do đó ta: (1) giữ `replicas_min = 2` (đủ gánh `8,000 req/s` thô, tức 3.2× tải trung bình), (2) chạy ở $\rho = 0.70$ để luôn có 30% headroom tức thời, và (3) kích hoạt scale-up sớm ngay khi `queue_depth` vượt ngưỡng nhỏ.

---

## 4. Kiến trúc hệ thống

```mermaid
flowchart LR
  CAM["100 Trạm Camera<br/>(10,000 req/s peak)"] --> LB["Ingress / gRPC LB<br/>blake2b(parcel_id)"]
  LB --> GW["api-gateway<br/>Deployment · IO-bound<br/>3–12 pods · scale: concurrency"]
  GW --> Q["Inference Queue / Batcher<br/>max_batch=64 · delay≤15ms"]
  Q --> GPU["gpu-classifier (ResNet-18 fp16)<br/>Deployment · 1× L4/pod<br/>2–4 pods · scale: queue_depth (KEDA)"]
  GPU --> PP["route-postproc<br/>Deployment · CPU (4 proc/pod)<br/>2–8 pods · scale: queue_depth"]
  PP --> BELT["PLC Cần gạt băng chuyền<br/>(SLO p95 ≤ 150 ms)"]
  GPU -.metrics.-> PROM["Prometheus + DCGM"]
  PROM --> KEDA["KEDA ScaledObject<br/>stabilizationWindow=45s"]
  KEDA --> GPU
```

- **Vì sao dùng Kubernetes `Deployment` + KEDA thay vì Serverless:** Tải chạy liên tục 24/7 (tối thiểu ~2,500 req/s) với SLO nghiêm ngặt 150 ms; Serverless có cold start GPU cao (15–60 s) và giá/request đắt hơn khi lưu lượng lớn.
- **Tín hiệu scale:** `api-gateway` scale theo `concurrency`; `gpu-classifier` và `route-postproc` scale theo `queue_depth` (tuyệt đối không dùng CPU vì đã chứng minh trong S2 rằng HPA theo CPU thất bại với tác vụ chờ IO/GPU).

---

## 5. GPU: loại nào, bao nhiêu cái, chia sẻ & quota thế nào

- **Loại GPU:** **NVIDIA L4 (24 GB VRAM, Ada Lovelace, hỗ trợ mạnh fp16/fp8 Tensor Core, TDP 72 W)**.
  - *So sánh:* Rẻ hơn nhiều so với A100/H100 (quá thừa cho ResNet-18 45 MB weight), nhanh và tiết kiệm điện hơn T4 thế hệ cũ, dễ thuê rộng rãi trên cloud (`~$0.80/GPU-giờ`).
- **Số lượng:** Tối thiểu **2 GPU** (chạy active-active trên 2 AZ), giờ cao điểm **4 GPU** (và trần burst 6 GPU).
- **Chế độ chia sẻ:** **`dedicated` (1 GPU nguyên cho mỗi replica, `nvidia.com/gpu: 1`)**.
  - *Lý do không dùng Time-Slicing hay MPS cho online serving:* Time-slicing gây jitter độ trễ khi context-switch giữa các pod, đe dọa trực tiếp SLO `150 ms` của băng chuyền; L4 không hỗ trợ MIG phần cứng (MIG chỉ có từ A100/A30/H100). Với `10,000 req/s`, mỗi GPU L4 đã chạy ~62–70% tải ở giờ cao điểm nên cấp nguyên 1 GPU/pod là tối ưu và ổn định nhất.
- **Chia sẻ giữa nhiều team bằng Kueue (`03-kueue-quota.yaml`):**
  - `ClusterQueue` quản lý tổng 6 L4 GPU.
  - `LocalQueue logix-serving` (ưu tiên cao): đảm bảo cứng 4 GPU cho online inference.
  - `LocalQueue logix-training` (ưu tiên thấp, cho team ML retrain model định kỳ): có thể **mượn** 2–4 GPU nhàn rỗi ngoài giờ cao điểm (00:00–17:00) với cơ chế **preemption** (tự động nhường lại GPU ngay khi giờ cao điểm đến).

---

## 6. Manifest Kubernetes (`submission/s3/manifests/`)

3 file manifest YAML hợp lệ đặt trong [manifests/](manifests/):
1. [01-gpu-classifier-deployment.yaml](manifests/01-gpu-classifier-deployment.yaml): `Deployment` + `Service` + `PodDisruptionBudget` cho `gpu-classifier`, yêu cầu `nvidia.com/gpu: 1` (số nguyên), có `startupProbe` và `readinessProbe` (`/ready` chỉ trả 200 sau khi load xong weight vào VRAM và chạy xong 1 batch warmup fp16).
2. [02-keda-scaledobject.yaml](manifests/02-keda-scaledobject.yaml): KEDA `ScaledObject` scale `gpu-classifier` từ `2 → 6` replica theo metric `queue_depth` từ Prometheus, kèm `stabilizationWindowSeconds: 45` khi scale-down (học từ bài học cold-start thrashing ở S2).
3. [03-kueue-quota.yaml](manifests/03-kueue-quota.yaml): `ResourceFlavor`, `ClusterQueue` và 2 `LocalQueue` phân bổ quota GPU giữa team serving và team training kèm chính sách preemption.

---

## 7. Khi hệ thống hỏng (3 tình huống đặc thù của LogiX-VN)

1. **Pod GPU nhận traffic sớm khi đang load weight / warmup cuDNN fp16 → spike độ trễ vượt 150 ms:**
   - *Phát hiện:* Cảnh báo Prometheus khi `nv_inference_request_duration_us` p95 > 120 ms trùng thời điểm pod mới chuyển trạng thái.
   - *Phản ứng:* `readinessProbe` trên `/ready` chặn hoàn toàn traffic từ `Service` cho đến khi weight đã nạp lên VRAM và batch warmup fp16 hoàn tất; luôn giữ `replicas_min = 2` ở 2 AZ để không bao giờ scale về 0.
2. **Bão đơn hàng cục bộ ở 1 kho lớn (ví dụ kho HCM) gây lệch tải hoặc hàng đợi phình to trong khi CPU pod vẫn < 20%:**
   - *Phát hiện:* Cảnh báo Prometheus/KEDA khi `queue_depth > 200` hoặc `queue_wait_ms > 50 ms` dù CPU utilization thấp.
   - *Phản ứng:* Định tuyến bằng `blake2b(parcel_id)` (đã chứng minh `imbalance = 1.03×` ở S2 thay vì chia theo mã kho `2.41×`); autoscale theo `queue_depth`; bật deadline shedding (ảnh chờ quá 120 ms đẩy thẳng về máng dự phòng thủ công để bảo vệ SLO cho các kiện kế tiếp).
3. **Một node GPU gặp lỗi phần cứng / ECC không sửa được (Xid fault), làm mất đột ngột 25% năng lực inference lúc cao điểm:**
   - *Phát hiện:* DCGM Exporter ghi nhận `DCGM_FI_DEV_XID_ERRORS > 0` hoặc `uncorrectable ECC > 0`, kết hợp `livenessProbe` thất bại.
   - *Phản ứng:* Node Problem Detector tự động `cordon`/`drain` node lỗi, Kubernetes schedule pod sang node dự phòng; nhờ thiết kế chạy ở $\rho = 0.70$, 3 replica còn lại vẫn gánh được `10,000 / 3 = 3,333 req/s < 4,000 req/s` trong lúc chờ pod mới Ready mà không sập hệ thống.

---

## 8. Chi phí và phương án rẻ hơn

### Chi phí phương án chính (NVIDIA L4 On-Demand, `$0.80 / GPU-giờ`)
- **Mức tối thiểu (2 GPU × 24h):** `48 GPU-giờ/ngày` = **`$38.40 / ngày`** (~`$1,152 / tháng`).
- **Mức đỉnh giả định chạy 24/24 (4 GPU × 24h):** `96 GPU-giờ/ngày` = **`$76.80 / ngày`** (~`$2,304 / tháng`).
- **Thực tế có autoscale (4 giờ cao điểm × 4 GPU + 20 giờ thường × 2 GPU):** `56 GPU-giờ/ngày` = **`$44.80 / ngày`** (~`$1,344 / tháng`).
- **Chi phí trên mỗi 1,000 request:** Với trung bình `2,500 req/s × 86,400 s = 216,000,000 req/ngày` (`216,000` nghìn request):
  $$\frac{\$44.80}{216{,}000} \approx \mathbf{\$0.00021 / 1{,}000\text{ requests}}\quad (\approx \$0.21 / 1\text{ triệu kiện hàng})$$

### Phương án rẻ hơn & cái giá phải trả
- **Phương án thay thế:** Chuyển model sang **TensorRT INT8** (tăng throughput ~1.8× trên L4) kết hợp dùng **Spot/Preemptible GPU** cho các replica scale-out (`replica 3–4`, giá giảm ~60% còn `~$0.32/GPU-giờ`), chỉ giữ 2 replica nền chạy On-Demand (hoặc Reserved 1 năm giảm ~35%).
  - **Tiết kiệm ước tính:** Giảm chi phí GPU từ `$44.80/ngày` xuống còn **`~$29–32/ngày`** (tiết kiệm ~30–35%, tương đương `~$0.00014 / 1,000 requests`).
- **Cái giá phải trả (trade-off):**
  1. **Rủi ro thu hồi Spot (interruption):** Spot GPU có thể bị thu hồi với thông báo trước 30–120 giây ngay trong giờ cao điểm 11.11, đòi hỏi cơ chế fallback sang On-Demand node pool để không vi phạm SLO 150 ms.
  2. **Chi phí kỹ thuật & độ chính xác INT8:** Cần bộ dữ liệu calibration và kiểm chứng lại `agreement ≥ 98%` mỗi khi retrain model; mất thêm thời gian build engine TensorRT theo đúng kiến trúc GPU (`sm_89` cho L4).
