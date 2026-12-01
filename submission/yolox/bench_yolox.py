"""Bonus (+6): YOLOX-tiny setup verification, GPU inference optimization, and ONNX export.

Requires:
  - data/yolox/YOLOX (git clone --depth 1 --branch 0.3.0 https://github.com/Megvii-BaseDetection/YOLOX.git)
  - data/yolox/yolox_tiny.pth (release 0.1.1rc0)
  - packages: torch, torchvision, opencv-python, loguru, tabulate, onnx, onnxruntime-gpu

Run from repo root:
    python submission/yolox/bench_yolox.py
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
YOLOX_REPO = ROOT / "data" / "yolox" / "YOLOX"
CKPT_PATH = ROOT / "data" / "yolox" / "yolox_tiny.pth"
IMG_PATH = YOLOX_REPO / "assets" / "dog.jpg"
ONNX_PATH = ROOT / "data" / "yolox" / "yolox_tiny.onnx"

if str(YOLOX_REPO) not in sys.path:
    sys.path.insert(0, str(YOLOX_REPO))

# Inference does not use pycocotools, but yolox.data.__init__ eagerly imports COCODataset.
# Stubbing avoids requiring a C/C++ build of pycocotools on Windows / Python 3.12.
if "pycocotools" not in sys.modules:
    _pct = types.ModuleType("pycocotools")
    _pct_coco = types.ModuleType("pycocotools.coco")
    _pct_coco.COCO = object
    _pct_eval = types.ModuleType("pycocotools.cocoeval")
    _pct_eval.COCOeval = object
    sys.modules["pycocotools"] = _pct
    sys.modules["pycocotools.coco"] = _pct_coco
    sys.modules["pycocotools.cocoeval"] = _pct_eval

import cv2
import numpy as np
import torch

# Expose PyTorch's bundled CUDA 12 / cuDNN 9 DLLs to onnxruntime-gpu on Windows
_torch_lib = Path(torch.__file__).resolve().parent / "lib"
if _torch_lib.exists():
    os.environ["PATH"] = str(_torch_lib) + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(_torch_lib))

import onnxruntime as ort

from yolox.data.data_augment import ValTransform
from yolox.data.datasets import COCO_CLASSES
from yolox.exp import get_exp
from yolox.utils import postprocess

WARMUP = 10
ITERS = 30
IMG_SIZE = (416, 416)


def load_model(device: torch.device):
    exp = get_exp(None, "yolox-tiny")
    exp.test_conf = 0.25
    exp.nmsthre = 0.45
    exp.test_size = IMG_SIZE
    model = exp.get_model()
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return exp, model


def bench_torch(model, x: torch.Tensor, iters: int = ITERS) -> dict:
    with torch.no_grad():
        for _ in range(WARMUP):
            _ = model(x)
        torch.cuda.synchronize()
        lats = []
        for _ in range(iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(x)
            torch.cuda.synchronize()
            lats.append((time.perf_counter() - t0) * 1000.0)
    med_ms = statistics.median(lats)
    bsz = x.shape[0]
    return {
        "batch": bsz,
        "median_ms": round(med_ms, 3),
        "p95_ms": round(sorted(lats)[int(0.95 * (len(lats) - 1))], 3),
        "img_s": round(bsz / (med_ms / 1000.0), 1),
        "sample_out": out,
    }


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    exp, model = load_model(device)
    preproc = ValTransform(legacy=False)

    raw_img = cv2.imread(str(IMG_PATH))
    assert raw_img is not None, f"Could not read {IMG_PATH}"
    ratio = min(IMG_SIZE[0] / raw_img.shape[0], IMG_SIZE[1] / raw_img.shape[1])

    # 1. End-to-end breakdown on dog.jpg (CPU preprocess vs GPU forward vs CPU NMS)
    t_pre, t_fwd, t_nms = [], [], []
    dets = []
    for i in range(WARMUP + ITERS):
        t0 = time.perf_counter()
        img_np, _ = preproc(raw_img, None, IMG_SIZE)
        x1 = torch.from_numpy(img_np).unsqueeze(0).float().to(device)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.no_grad():
            outputs = model(x1)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        res = postprocess(outputs, exp.num_classes, exp.test_conf, exp.nmsthre, class_agnostic=True)
        t3 = time.perf_counter()
        if i >= WARMUP:
            t_pre.append((t1 - t0) * 1000.0)
            t_fwd.append((t2 - t1) * 1000.0)
            t_nms.append((t3 - t2) * 1000.0)
        if i == WARMUP + ITERS - 1 and res[0] is not None:
            for row in res[0].cpu().numpy():
                box = (row[:4] / ratio).round(1).tolist()
                score = float(row[4] * row[5])
                cls_id = int(row[6])
                dets.append({"class": COCO_CLASSES[cls_id], "score": round(score, 4), "box_xyxy": box})

    breakdown = {
        "cpu_preprocess_ms": round(statistics.median(t_pre), 3),
        "gpu_forward_ms": round(statistics.median(t_fwd), 3),
        "cpu_postprocess_nms_ms": round(statistics.median(t_nms), 3),
    }
    print("End-to-end dog.jpg detections:", dets)
    print("Stage breakdown (median ms):", breakdown)

    # 2. Pure GPU inference benchmarks: baseline fp32 b1 -> b16 -> fp16 -> channels_last
    img_np, _ = preproc(raw_img, None, IMG_SIZE)
    base_t = torch.from_numpy(img_np).unsqueeze(0).float()

    x_b1 = base_t.to(device)
    r_b1 = bench_torch(model, x_b1)
    ref_out_b1 = r_b1.pop("sample_out").float().cpu().numpy()

    x_b16 = base_t.repeat(16, 1, 1, 1).to(device)
    r_b16 = bench_torch(model, x_b16)
    r_b16.pop("sample_out")

    model_fp16 = model.half()
    x_b16_fp16 = x_b16.half()
    r_fp16 = bench_torch(model_fp16, x_b16_fp16)
    fp16_out_b1 = r_fp16.pop("sample_out")[0:1].float().cpu().numpy()
    r_fp16["max_abs_diff_vs_fp32"] = round(float(np.abs(fp16_out_b1 - ref_out_b1).max()), 5)

    torch.backends.cudnn.benchmark = True
    model_nhwc = model_fp16.to(memory_format=torch.channels_last)
    x_nhwc = x_b16_fp16.to(memory_format=torch.channels_last)
    r_nhwc = bench_torch(model_nhwc, x_nhwc)
    nhwc_out_b1 = r_nhwc.pop("sample_out")[0:1].float().cpu().numpy()
    r_nhwc["max_abs_diff_vs_fp32"] = round(float(np.abs(nhwc_out_b1 - ref_out_b1).max()), 5)

    # 3. Export ONNX and benchmark on ONNX Runtime
    _, model_export = load_model(torch.device("cpu"))
    dummy = torch.randn(1, 3, IMG_SIZE[0], IMG_SIZE[1])
    torch.onnx.export(
        model_export,
        dummy,
        str(ONNX_PATH),
        input_names=["images"],
        output_names=["output"],
        dynamic_axes={"images": {0: "batch"}, "output": {0: "batch"}},
        opset_version=17,
    )
    print(f"Exported ONNX to {ONNX_PATH} ({ONNX_PATH.stat().st_size / 1e6:.2f} MB)")

    avail_providers = ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail_providers else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(ONNX_PATH), providers=providers)
    active_provider = sess.get_providers()[0]

    ort_results = {}
    onnx_dets = []
    for bsz in (1, 16):
        inp = np.repeat(img_np[None, ...].astype(np.float32), bsz, axis=0)
        for _ in range(WARMUP):
            _ = sess.run(["output"], {"images": inp})
        lats = []
        for _ in range(ITERS):
            t0 = time.perf_counter()
            ort_out = sess.run(["output"], {"images": inp})[0]
            lats.append((time.perf_counter() - t0) * 1000.0)
        med_ms = statistics.median(lats)
        abs_diff = np.abs(ort_out[0:1] - ref_out_b1)
        if bsz == 1:
            res_ort = postprocess(torch.from_numpy(ort_out), exp.num_classes, exp.test_conf, exp.nmsthre, class_agnostic=True)
            if res_ort[0] is not None:
                for row in res_ort[0].numpy():
                    onnx_dets.append({
                        "class": COCO_CLASSES[int(row[6])],
                        "score": round(float(row[4] * row[5]), 4),
                        "box_xyxy": (row[:4] / ratio).round(1).tolist(),
                    })
        ort_results[f"onnx_b{bsz}"] = {
            "provider": active_provider,
            "batch": bsz,
            "median_ms": round(med_ms, 3),
            "p95_ms": round(sorted(lats)[int(0.95 * (len(lats) - 1))], 3),
            "img_s": round(bsz / (med_ms / 1000.0), 1),
            "max_abs_diff_vs_torch_fp32": round(float(abs_diff.max()), 6),
            "mean_abs_diff_vs_torch_fp32": round(float(abs_diff.mean()), 6),
        }

    summary = {
        "env": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "ort": ort.__version__,
            "ort_active_provider": active_provider,
        },
        "dog_detections_torch": dets,
        "dog_detections_onnx": onnx_dets,
        "end_to_end_breakdown_b1": breakdown,
        "torch_benchmarks": {
            "baseline_fp32_b1": r_b1,
            "batch16_fp32": r_b16,
            "batch16_fp16": r_fp16,
            "batch16_fp16_nhwc": r_nhwc,
        },
        "onnx_benchmarks": ort_results,
    }

    print("\n=== YOLOX-tiny Summary ===")
    for k, v in summary["torch_benchmarks"].items():
        print(f"  {k:20s}: {v['img_s']:8.1f} img/s  median={v['median_ms']:6.2f} ms")
    for k, v in summary["onnx_benchmarks"].items():
        print(f"  {k:20s}: {v['img_s']:8.1f} img/s  median={v['median_ms']:6.2f} ms  "
              f"provider={v['provider']}  max_diff={v['max_abs_diff_vs_torch_fp32']}")

    out_path = ROOT / "results" / "yolox" / "bench_yolox.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
