# Bonus (+1) · So sánh Ray local với `multiprocessing` (`spawn`) cho bài toán Sharding (S2 Bậc 5)

- **Code tái lập:** [ray_shard.py](ray_shard.py)
- **Kết quả raw:** [results/bonus/ray_shard.json](../../results/bonus/ray_shard.json)
- **Bài toán:** Chia 6,000 kiện hàng cho 4 worker bằng cùng hàm `shard_key`/`shard_of` (`blake2b`) và chạy `w2_checksum` như `lab/s2/distdata.py`.

---

## 1. Bảng so sánh hiệu năng & tính đúng đắn

| Phương pháp | Thời gian chạy (s) | Speed-up (so với `mp.spawn`) | Xử lý đúng 1 lần | Trùng / Mất | Imbalance |
|---|---:|---:|---:|---:|---:|
| `multiprocessing` (`spawn`, `lab/s2/distdata.py`) | **6.799 s** | 1.00× | 6,000 / 6,000 | 0 / 0 | 1.03× |
| Ray local — khởi tạo cụm (`ray.init`) | 10.968 s | *(1 lần duy nhất)* | — | — | — |
| Ray local — lượt chạy đầu (`cold task`) | **1.231 s** | **5.52×** | 6,000 / 6,000 | 0 / 0 | 1.03× |
| Ray local — lượt chạy ấm (`warm task`) | **0.979 s** | **6.94×** | 6,000 / 6,000 | 0 / 0 | 1.03× |

---

## 2. So sánh độ phức tạp & đánh đổi kỹ thuật

1. **Độ phức tạp code:**
   - Với `multiprocessing`: phải tự quản lý `mp.get_context("spawn")`, tạo `ctx.Queue()`, khởi tạo danh sách `Process`, gọi `start()`, lấy kết quả qua `out.get()`, gọi `join()`, và tự xử lý quy tắc pickle/import dưới `spawn`.
   - Với Ray: chỉ cần 1 decorator `@ray.remote`, đưa dữ liệu dùng chung 1 lần vào bộ nhớ chia sẻ bằng `ray.put(ids)`, và thu kết quả bằng `ray.get([_ray_worker.remote(...) for r in range(4)])` — code ngắn hơn và có thể mở rộng ra nhiều máy mà hầu như không đổi logic.
2. **Đánh đổi Cold Start vs Steady State:**
   - **Nếu chỉ chạy 1 lần duy nhất (one-shot):** `mp.spawn` (`6.80 s`) nhanh hơn tổng thời gian Ray (`10.97 + 1.23 = 12.20 s`) do Ray phải dựng local GCS và Plasma Object Store.
   - **Nếu chạy dịch vụ lâu dài / nhiều batch liên tiếp:** Ray giữ sẵn pool worker và chia sẻ dữ liệu qua Plasma shared-memory (không phải pickle lặp lại mảng `ids` cho 4 process), giúp mỗi lượt chạy chỉ còn **`0.98 s`** — **nhanh hơn 6.94×** so với `mp.spawn`.
