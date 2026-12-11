"""
Real-Time Dynamic Object Detection Demo using THU-MIG/yolov10.

Generates a 120-frame (30 FPS) dynamic video sequence with both camera ego-motion
and independent moving foreground objects, runs NMS-free YOLOv10-N and YOLOv10-S
real-time inference, and saves annotated videos, keyframes, benchmark charts, and metrics.
"""

import json
import os
import time
import urllib.request
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

# PyTorch 2.6 defaults torch.load(weights_only=True); allow official THU-MIG/yolov10 checkpoints.
_orig_torch_load = torch.load
torch.load = lambda *args, **kwargs: _orig_torch_load(*args, **{**kwargs, "weights_only": False})

from ultralytics import YOLOv10


ASSETS_DIR = Path("yolov10/ultralytics/assets")
DEMO_DIR = Path("demo")
WEIGHTS_DIR = DEMO_DIR / "weights"
DEMO_DIR.mkdir(parents=True, exist_ok=True)
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

WEIGHT_URLS = {
    "yolov10n.pt": "https://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10n.pt",
    "yolov10s.pt": "https://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10s.pt",
}


def ensure_weights(filename: str) -> Path:
    """Download official THU-MIG/yolov10 release weights if not cached locally."""
    dest = WEIGHTS_DIR / filename
    if not dest.exists():
        print(f"Downloading {filename} from THU-MIG/yolov10 releases...")
        urllib.request.urlretrieve(WEIGHT_URLS[filename], dest)
    return dest


def create_dynamic_video(out_path: Path, num_frames: int = 120, fps: int = 30) -> Path:
    """Create a 960x540 dynamic video simulating camera pan/zoom + moving objects."""
    bus = cv2.imread(str(ASSETS_DIR / "bus.jpg"))
    zidane = cv2.imread(str(ASSETS_DIR / "zidane.jpg"))
    if bus is None or zidane is None:
        raise FileNotFoundError("Could not load bus.jpg or zidane.jpg from yolov10/ultralytics/assets")

    out_w, out_h = 960, 540
    # Resize bus to be larger than output frame so we can pan/zoom smoothly
    bg_base = cv2.resize(bus, (1280, 960))
    fg_patch = cv2.resize(zidane, (260, 160))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (out_w, out_h))

    for i in range(num_frames):
        t = i / max(1, num_frames - 1)
        # Smooth sinusoidal camera pan + slight zoom
        x_off = int(160 * (0.5 + 0.5 * np.sin(2 * np.pi * t)))
        y_off = int(200 * (0.5 - 0.5 * np.cos(2 * np.pi * t)))
        crop = bg_base[y_off : y_off + out_h, x_off : x_off + out_w].copy()

        # Overlay moving foreground patch (simulating independent dynamic object motion)
        fg_x = int(40 + (out_w - fg_patch.shape[1] - 80) * t)
        fg_y = int(out_h - fg_patch.shape[0] - 30 - 60 * abs(np.sin(3 * np.pi * t)))
        crop[fg_y : fg_y + fg_patch.shape[0], fg_x : fg_x + fg_patch.shape[1]] = fg_patch

        writer.write(crop)

    writer.release()
    return out_path


def run_inference_benchmark(
    weight_file: str,
    label: str,
    video_path: Path,
    out_video_path: Path,
    device: str,
    save_keyframes: bool = False,
) -> dict:
    """Run frame-by-frame YOLOv10 inference, record latency/FPS, and save annotated video."""
    weight_path = ensure_weights(weight_file)
    model = YOLOv10(str(weight_path))
    model.to(device)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    # Warmup on GPU/CPU
    for _ in range(10):
        _ = model.predict(frames[0], imgsz=640, conf=0.30, verbose=False, device=device)
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))

    latencies_ms = []
    det_counts = []
    class_totals = {}
    keyframe_indices = {0, len(frames) // 2, len(frames) - 10}

    for idx, frame in enumerate(frames):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        results = model.predict(frame, imgsz=640, conf=0.30, verbose=False, device=device)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        res = results[0]
        boxes = res.boxes
        n_det = len(boxes) if boxes is not None else 0
        det_counts.append(n_det)
        if boxes is not None:
            for cls_id in boxes.cls.tolist():
                cname = res.names[int(cls_id)]
                class_totals[cname] = class_totals.get(cname, 0) + 1

        annotated = res.plot()
        inst_fps = 1000.0 / max(dt_ms, 1e-3)
        hud = f"{label} (NMS-Free) | Frame {idx+1}/{len(frames)} | {dt_ms:.2f} ms ({inst_fps:.1f} FPS) | Objects: {n_det}"
        cv2.rectangle(annotated, (10, 10), (width - 10, 44), (20, 24, 35), -1)
        cv2.putText(annotated, hud, (20, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 180), 2)
        writer.write(annotated)

        if save_keyframes and idx in keyframe_indices:
            cv2.imwrite(str(DEMO_DIR / f"sample_frame_{idx+1:03d}.jpg"), annotated)

    writer.release()

    lat_arr = np.array(latencies_ms)
    return {
        "model": label,
        "weight_file": weight_file,
        "device": device,
        "num_frames": len(frames),
        "mean_latency_ms": round(float(lat_arr.mean()), 2),
        "median_latency_ms": round(float(np.median(lat_arr)), 2),
        "p95_latency_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "mean_fps": round(float(1000.0 / lat_arr.mean()), 2),
        "avg_detections_per_frame": round(float(np.mean(det_counts)), 2),
        "class_detection_totals": class_totals,
        "latencies_ms": [round(float(x), 2) for x in latencies_ms],
        "output_video": str(out_video_path),
    }


def save_benchmark_chart(stats_list: list[dict], out_path: Path) -> None:
    """Plot per-frame latency and average FPS comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)

    for s in stats_list:
        ax1.plot(s["latencies_ms"], label=f"{s['model']} (mean {s['mean_latency_ms']} ms)", linewidth=1.6)
    ax1.axhline(33.33, color="#e11d48", linestyle="--", linewidth=1.2, label="30 FPS Budget (33.33 ms)")
    ax1.set_title("Per-Frame End-to-End Latency (Dynamic Video)")
    ax1.set_xlabel("Frame Index")
    ax1.set_ylabel("Latency (ms)")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5)

    models = [s["model"] for s in stats_list]
    fps_vals = [s["mean_fps"] for s in stats_list]
    colors = ["#2563eb", "#0d9488"]
    bars = ax2.bar(models, fps_vals, color=colors[: len(models)], width=0.5)
    ax2.axhline(30.0, color="#e11d48", linestyle="--", linewidth=1.2, label="Real-Time Threshold (30 FPS)")
    for bar, val in zip(bars, fps_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 2, f"{val:.1f} FPS", ha="center", fontweight="bold")
    ax2.set_title("Average Throughput (FPS)")
    ax2.set_ylabel("Frames Per Second (FPS)")
    ax2.set_ylim(0, max(fps_vals) * 1.18)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Running on device: {device} ({gpu_name})")

    video_path = create_dynamic_video(DEMO_DIR / "dynamic_scene.mp4", num_frames=120, fps=30)
    print(f"Generated dynamic test video: {video_path}")

    stats_n = run_inference_benchmark(
        "yolov10n.pt",
        "YOLOv10-N",
        video_path,
        DEMO_DIR / "output_yolov10n_dynamic.mp4",
        device=device,
        save_keyframes=False,
    )
    stats_s = run_inference_benchmark(
        "yolov10s.pt",
        "YOLOv10-S",
        video_path,
        DEMO_DIR / "output_yolov10s_dynamic.mp4",
        device=device,
        save_keyframes=True,
    )

    save_benchmark_chart([stats_n, stats_s], DEMO_DIR / "benchmark_chart.png")

    summary = {
        "hardware": gpu_name,
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "results": [
            {k: v for k, v in s.items() if k != "latencies_ms"} for s in (stats_n, stats_s)
        ],
    }
    (DEMO_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
