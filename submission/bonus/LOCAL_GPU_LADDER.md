# Bonus (+1) · Local GPU Verification Ladder

Môi trường cài đặt và kiểm chứng trực tiếp trên laptop Windows 11 với GPU rời **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (dùng để chạy toàn bộ Phần ① thay vì Colab/Kaggle).

## Verification Ladder (5 tầng từ phần cứng đến ứng dụng)

| Bậc | Tầng kiểm chứng | Lệnh thực thi | Kết quả thực tế trên máy | Trạng thái |
|---|---|---|---|---|
| **L1** | Phần cứng & Driver OS | `nvidia-smi` | `NVIDIA GeForce RTX 3050 6GB Laptop GPU`, Driver `617.14` (WDDM), CUDA UMD `13.4`, VRAM `6144 MiB` | ✓ |
| **L2** | CUDA Runtime & PyTorch | `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_capability(0))"` | `torch 2.5.1+cu121`, `cuda_runtime 12.1`, `cuda_available=True`, `capability=(8, 6)` (`sm_86`, Ampere) | ✓ |
| **L3** | cuDNN | `python -c "import torch; print(torch.backends.cudnn.version())"` | `cudnn 90100` (9.1.0), `vram_total = 6143.5 MiB` | ✓ |
| **L4** | Phép tính thực trên GPU + Tensor Core | Nhân ma trận `4096×4096` (warmup + `torch.cuda.synchronize()`) | CPU `398.2 ms` → GPU fp32 `31.42 ms` (**12.7×**) → GPU fp16 `9.59 ms` (**41.5×**), `max_diff_fp32 = 3.20e-04` | ✓ |
| **L5** | Workload đầy đủ (ResNet-18 S1) | `python run.py check env` & `python run.py s1 bench --tag amp` | `results/env.json` (`valid: true`), `results/s1.json`: Infer **`20,558.4 img/s`** (`7.78×`), `agreement = 0.9985` | ✓ |

## Lệnh tái lập nhanh (L2–L4)

```powershell
nvidia-smi
python -c "import time, torch
print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'avail:', torch.cuda.is_available())
print('gpu:', torch.cuda.get_device_name(0), 'cap:', torch.cuda.get_device_capability(0), 'cudnn:', torch.backends.cudnn.version())
N = 4096
a, b = torch.randn(N, N), torch.randn(N, N)
t0 = time.perf_counter(); c_cpu = a @ b; t_cpu = (time.perf_counter()-t0)*1000
ag, bg = a.cuda(), b.cuda(); _ = ag @ bg; torch.cuda.synchronize()
t0 = time.perf_counter(); c_gpu = ag @ bg; torch.cuda.synchronize(); t_fp32 = (time.perf_counter()-t0)*1000
ah, bh = ag.half(), bg.half(); _ = ah @ bh; torch.cuda.synchronize()
t0 = time.perf_counter(); _ = ah @ bh; torch.cuda.synchronize(); t_fp16 = (time.perf_counter()-t0)*1000
print(f'CPU={t_cpu:.1f}ms, GPU_fp32={t_fp32:.2f}ms ({t_cpu/t_fp32:.1f}x), GPU_fp16={t_fp16:.2f}ms ({t_cpu/t_fp16:.1f}x)')"
```

## Ý nghĩa kiểm chứng
- Mỗi bậc cô lập một lỗi phổ biến: L1 xác nhận driver kernel hoạt động; L2 xác nhận wheel PyTorch `cu121` khớp driver `617.14` và nhận kiến trúc `sm_86`; L3 xác nhận cuDNN sẵn sàng cho conv2d; L4 chứng minh Tensor Core fp16 thực sự kích hoạt (nhanh gấp **3.28×** so với fp32 và **41.5×** so với CPU); L5 xác nhận end-to-end với `results/env.json` và `results/s1.json`.
