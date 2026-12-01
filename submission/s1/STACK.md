# S1 · GPU Stack (`results/env.json`)

## 1. Chuỗi từ phần cứng đến framework trên máy đo

Thông số trích từ `results/env.json` (Windows 11, AMD64, 12 vCPU, Python 3.12.8):

```text
[Ứng dụng]          lab/s1/pipeline.py (ResNet-18, 10k ảnh 64×64)
     │
[Framework]         PyTorch 2.5.1+cu121 + torchvision 0.20.1+cu121
     │
[Thư viện nhân DL]  cuDNN 90100 (9.1.0)
     │
[CUDA Runtime]      CUDA 12.1 (đóng gói cùng wheel PyTorch cu121)
     │
[GPU Driver]        NVIDIA Driver 617.14 (WDDM, Windows 11, hỗ trợ CUDA UMD 13.4)
     │
[Phần cứng GPU]     NVIDIA GeForce RTX 3050 6GB Laptop GPU
                    Kiến trúc Ampere · Compute Capability 8.6 (sm_86) · 6144 MiB VRAM
```

## 2. Trả lời hai câu hỏi về tương thích stack

### Câu 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?

- **Lỗi gặp phải:** Khi khởi tạo CUDA (`torch.cuda.is_available()` trả về `False` kèm cảnh báo, hoặc gọi `.to("cuda")` bị crash), hệ thống báo lỗi kiểu `CUDA driver version is insufficient for CUDA runtime version` (mã lỗi `cudaErrorInsufficientDriver`, error 35).
- **Tầng xảy ra lỗi:** Nằm ở **giao diện giữa CUDA Runtime và GPU Driver** (CUDA Driver API). CUDA Runtime có tính tương thích ngược (driver mới chạy được CUDA runtime cũ hơn — như trên máy này Driver 617.14 hỗ trợ tới CUDA 13.4 chạy tốt PyTorch `cu121`), nhưng **không** tương thích xuôi: driver cũ không hiểu các lời gọi ABI mới của CUDA Runtime.

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn (`sm_86`) sẽ ra sao?

- **Kết quả:** Khi thực thi kernel trên GPU, chương trình sẽ báo lỗi **`CUDA error: no kernel image is available for execution on the device`** (hoặc cảnh báo không tương thích compute capability lúc khởi chạy).
- **Lý do:** `sm_90` là mã máy (SASS) biên dịch riêng cho kiến trúc Hopper (ví dụ H100, compute capability 9.0), trong khi RTX 3050 của máy này là kiến trúc Ampere (`sm_86`, compute capability 8.6). GPU không thể chạy trực tiếp mã máy biên dịch cho thế hệ kiến trúc mới hơn; chỉ khi image có kèm mã trung gian PTX cho tập lệnh cũ hơn hoặc biên dịch fatbin có chứa `sm_86` thì JIT mới dịch được để chạy.
