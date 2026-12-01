# Bonus (+2) · `torch.distributed` (Gloo CPU) All-Reduce so với công thức Ring

- **Code tái lập:** [gloo_allreduce.py](gloo_allreduce.py)
- **Kết quả raw:** [results/bonus/gloo_allreduce.json](../../results/bonus/gloo_allreduce.json)
- **Môi trường:** Windows 11, Python 3.12.8, PyTorch `2.5.1+cu121`, backend `gloo` (CPU), `USE_LIBUV=0` (bắt buộc trên Windows wheel không build libuv), start method `spawn`, 3 lượt warmup + 10 lượt đo (lấy median).

---

## 1. Băng thông điểm-điểm $B$ trên loopback

Đo bằng `dist.send` / `dist.recv` hai chiều (ping-pong) với tensor `float32` kích thước `32 MB` giữa 2 process:
- Thời gian truyền 1 chiều (median): **`25.01 ms`**
- Băng thông hiệu dụng đo được: **`B = 1,279.4 MB/s`**

---

## 2. Kết quả đo `dist.all_reduce` so với công thức Ring

Công thức lý thuyết Ring All-Reduce:
$$T_{\text{ring}} = \frac{2(N - 1)}{N} \cdot \frac{S}{B}$$

| Số process $N$ | Kích thước $S$ | Đo thực tế (median) | Công thức Ring $T_{\text{ring}}$ | Tỷ lệ `Đo / Ring` | Kiểm tra tổng đúng |
|---:|---:|---:|---:|---:|:---:|
| 2 | 8 MB | **46.36 ms** | 6.25 ms | 7.41× | ✓ |
| 2 | 32 MB | **181.74 ms** | 25.01 ms | 7.27× | ✓ |
| 2 | 64 MB | **420.19 ms** | 50.02 ms | 8.40× | ✓ |
| 4 | 8 MB | **38.53 ms** | 9.38 ms | 4.11× | ✓ |
| 4 | 32 MB | **119.49 ms** | 37.52 ms | 3.18× | ✓ |
| 4 | 64 MB | **206.15 ms** | 75.04 ms | **2.75×** | ✓ |

---

## 3. Phân tích vì sao thực tế chênh với công thức lý thuyết

1. **Giả định lý tưởng của công thức Ring:** Công thức $2(N-1)/N \cdot S / B$ giả định mỗi rank có đường truyền mạng **độc lập full-duplex** băng thông $B$, độ trễ đồng bộ bằng 0, và chi phí phép cộng `SUM` trên CPU bằng 0. Thực tế trên 1 máy Windows:
   - Toàn bộ $N$ process chia sẻ cùng **Windows TCP loopback stack** và bus RAM.
   - Chi phí sao chép bộ nhớ user↔kernel của socket TCP và cộng `float32` trên CPU cộng dồn vào thời gian thực đo.
2. **Vì sao tỷ lệ `Đo / Ring` giảm mạnh khi tăng lên $N=4$ và $S=64\text{ MB}$ (`8.40×` → `2.75×`):**
   - Gloo trên CPU chia tensor lớn thành nhiều chunk nhỏ để chạy pipeline giữa truyền TCP và phép cộng reduction (`ring_chunked` / `halving-doubling`). Khi $N=4$, mỗi rank chỉ giữ và cộng chunk `1/4` kích thước tensor (`16 MB` cho `64 MB` tổng), tận dụng tốt hơn nhiều core CPU và cache L3 so với $N=2$ (`32 MB`/chunk), nên thời gian đo thực tế ở $N=4$ (`206.15 ms`) thậm chí nhanh hơn $N=2$ (`420.19 ms`) và tiệm cận công thức lý thuyết hơn (`2.75×`).
