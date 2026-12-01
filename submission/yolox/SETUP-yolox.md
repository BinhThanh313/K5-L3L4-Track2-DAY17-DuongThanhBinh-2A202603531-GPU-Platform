# Bonus YOLOX (+2) · Hướng dẫn dựng môi trường tái lập được (`SETUP-yolox.md`)

## 1. Môi trường & nguồn tải chính thức

- **OS / Python:** Windows 11 (AMD64), Python `3.12.8`
- **GPU & Runtime:** NVIDIA GeForce RTX 3050 6GB (`sm_86`), Driver `617.14`, PyTorch `2.5.1+cu121`, `torchvision 0.20.1+cu121`, `opencv-python 4.12.0`, `tabulate 0.9.0`
- **Source YOLOX:** `https://github.com/Megvii-BaseDetection/YOLOX.git` (tag **`0.3.0`**, commit `41977848`) → lưu tại `data/yolox/YOLOX` *(không commit vào repo)*.
- **Weights YOLOX-tiny:** `https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth` (`38.86 MB`) → lưu tại `data/yolox/yolox_tiny.pth` *(không commit vào repo)*.
- **Ảnh mẫu:** `data/yolox/YOLOX/assets/dog.jpg` (đi kèm tag `0.3.0`).

---

## 2. Các bước cài đặt tái lập được (từ root repo)

```powershell
# 1. Tải source YOLOX tag 0.3.0 và weights yolox_tiny.pth vào data/yolox/ (đã gitignore)
New-Item -ItemType Directory -Force -Path data\yolox | Out-Null
git clone --depth 1 --branch 0.3.0 https://github.com/Megvii-BaseDetection/YOLOX.git data\yolox\YOLOX
curl.exe -L -o data\yolox\yolox_tiny.pth https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth

# 2. Chỉ cài các gói nhẹ cần cho inference + ONNX (KHÔNG chạy `pip install -e .` hay full requirements.txt)
python -m pip install loguru thop onnx "onnxruntime-gpu==1.20.2"

# 3. Chạy kiểm chứng inference + benchmark tối ưu + export ONNX
python submission/yolox/bench_yolox.py
```

---

## 3. Các lỗi thực tế gặp phải & cách xử lý

| # | Lỗi thực tế gặp phải | Nguyên nhân | Cách sửa |
|---|---|---|---|
| 1 | Tránh `pip install -e .` và `requirements.txt` của YOLOX trên Windows + Python 3.12 | `setup.py` và `requirements.txt` kéo theo các gói cần biên dịch C/C++ (MSVC Build Tools) và pin phiên bản cũ không tương thích Python 3.12 / PyTorch 2.5 | Chỉ thêm `data/yolox/YOLOX` vào `sys.path` trong `bench_yolox.py` và cài đúng các gói nhẹ thực sự cần cho inference |
| 2 | `ModuleNotFoundError: No module named 'thop'` tại `yolox/utils/model_utils.py:11` | `yolox.utils.__init__` import `model_utils` (chứa hàm đếm FLOPs dùng `thop`) ngay cả khi chỉ chạy inference | Cài gói pure-Python nhẹ `pip install thop` |
| 3 | `ModuleNotFoundError: No module named 'pycocotools'` tại `yolox/data/datasets/coco.py:10` | `yolox.data.__init__` import toàn bộ `datasets.*` (`COCODataset`), dù inference không dùng `pycocotools` | Tạo stub module gọn (`types.ModuleType`) cho `pycocotools` trước khi import `yolox` trong `bench_yolox.py`, không cần compiler C để build `pycocotools` |
| 4 | `onnxruntime-gpu` bản mới nhất báo thiếu `cublasLt64_13.dll` (`Require cuDNN 9.* and CUDA 13.*`) và fallback về `CPUExecutionProvider` | Wheel `onnxruntime-gpu` ≥ 1.24 yêu cầu bộ DLL CUDA 13 trong `PATH`, trong khi PyTorch `2.5.1+cu121` đi kèm DLL **CUDA 12.1 + cuDNN 9** trong `torch/lib` | Pin `onnxruntime-gpu==1.20.2` (hỗ trợ CUDA 12 + cuDNN 9) và thêm `Path(torch.__file__).parent / "lib"` vào `PATH` / `os.add_dll_directory` trước khi import `onnxruntime` |
| 5 | `torch.load(..., weights_only=...)` cảnh báo tương thích trên PyTorch 2.5 | Checkpoint `yolox_tiny.pth` cũ lưu dict chứa metadata ngoài tensor thuần | Truyền tường minh `weights_only=False` khi nạp checkpoint uy tín từ upstream YOLOX |

---

## 4. Xác nhận chạy thành công trên `dog.jpg`

Chạy `python submission/yolox/bench_yolox.py` nhận diện chính xác các vật thể trên ảnh mẫu `assets/dog.jpg` (ví dụ `bicycle` score `0.887`, `car` score `0.699`, `cat`/`dog` score `0.555`) và lưu đầy đủ kết quả benchmark + ONNX tại [results/yolox/bench_yolox.json](../../results/yolox/bench_yolox.json). Xem phân tích tốc độ và ONNX tại [BENCHMARK-yolox.md](BENCHMARK-yolox.md).
