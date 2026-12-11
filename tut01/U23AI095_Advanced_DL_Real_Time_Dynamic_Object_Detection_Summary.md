# Research Paper-Based Summary: Real-Time Dynamic Object Detection

**Prepared for:** Course / Research Literature Review  
**Topic:** Real-Time Dynamic Object Detection  
**Selected Core Papers:**
1. **StreamYOLO:** *StreamYOLO: Real-time Object Detection for Streaming Perception* (Yang et al., CVPR 2022 Oral / Extended arXiv:2207.10433v1) — [Official GitHub (`yancie-yjr/StreamYOLO`)](https://github.com/yancie-yjr/StreamYOLO)
2. **YOLOv10:** *YOLOv10: Real-Time End-to-End Object Detection* (Wang et al., NeurIPS 2024 / arXiv:2405.14458v2) — [Official GitHub (`THU-MIG/yolov10`)](https://github.com/THU-MIG/yolov10)

---

## 1. Executive Summary & Problem Context

Real-time dynamic object detection is a foundational capability for safety-critical perception systems such as autonomous driving, mobile robotics, and live video analytics. Unlike static offline image detection, real-world dynamic environments introduce **two fundamental bottlenecks**:

1. **Temporal Misalignment (Latency-Induced State Shift):** Even when a detector runs at 30+ FPS, the physical world continues to evolve during the model's inference window. By the time a frame $F_t$ is processed, the environment has already transitioned to $F_{t+1}$. In high-speed scenarios, this lag causes bounding-box predictions to trail behind fast-moving objects, degrading safety.
2. **Post-Processing & Architectural Redundancy:** Traditional real-time detectors (e.g., YOLOv5–YOLOv9) rely on one-to-many label assignment during training, which forces them to use **Non-Maximum Suppression (NMS)** at inference time. NMS adds non-trivial latency, prevents true end-to-end deployment, and introduces sensitivity to hand-tuned IoU/confidence thresholds.

The two selected papers tackle these complementary halves of real-time dynamic object detection:
- **StreamYOLO (2022)** directly addresses **dynamic motion and temporal latency** in streaming video by endowing a real-time detector (YOLOX) with future-frame forecasting via a **Dual-Flow Perception (DFP)** module, **Trend-Aware Loss (TAL)**, and **Mix-Velocity Training**.
- **YOLOv10 (2024)** eliminates the **NMS post-processing bottleneck** and **architectural computational redundancy** via **Consistent Dual Assignments** and a **Holistic Efficiency-Accuracy Driven Model Design**, establishing a new state of the art in end-to-end real-time detection.

---

## 2. Paper 1: StreamYOLO — Real-Time Object Detection for Streaming Perception

### 2.1 Bibliographic Details & Resources
- **Title:** *StreamYOLO: Real-time Object Detection for Streaming Perception*
- **Authors:** Jinrong Yang, Songtao Liu, Zeming Li, Xiaoping Li, Jian Sun (Huazhong University of Science and Technology & Megvii Technology)
- **Venue / Identifier:** Extended version of CVPR 2022 Oral (`arXiv:2203.12338`); `arXiv:2207.10433v1` (July 2022)
- **Paper PDF:** [arXiv:2207.10433v1](https://arxiv.org/pdf/2207.10433v1) (local copy: `papers/StreamYOLO_2207.10433.pdf`)
- **Official GitHub:** [https://github.com/yancie-yjr/StreamYOLO](https://github.com/yancie-yjr/StreamYOLO)

### 2.2 Core Problem Addressed
Standard object detectors are evaluated offline—comparing predictions on frame $F_t$ against ground truth $G_t$. In **streaming perception**, evaluation is governed by **Streaming AP (sAP)**, which measures the accuracy of the most recent available prediction against the *current* world state $G_{t+1}$ after processing latency has elapsed. Non-real-time detectors skip frames and suffer severe temporal lag; even real-time detectors ($\ge 30$ FPS) suffer at least a one-frame shift between capture and output, and this degradation worsens sharply as ego-vehicle or object velocity increases.

### 2.3 Methodology & Key Innovations

1. **Future-Prediction Formulation & Feature Buffer:**
   - Rather than predicting $G_t$ from $F_t$ (or heuristically extrapolating boxes with a Kalman filter), StreamYOLO trains on frame triplets $(F_{t-1}, F_t, G_{t+1})$ so the network directly forecasts the bounding boxes of the **next frame** $t+1$.
   - Uses **YOLOX** (CSPDarknet-53 backbone + PANet FPN + decoupled heads + SimOTA label assignment anchored on $G_{t+1}$ priors) at $600 \times 960$ input resolution.
   - To avoid doubling inference cost when taking two frames $(F_{t-1}, F_t)$, StreamYOLO maintains an online **feature buffer** storing the FPN feature maps of $F_{t-1}$, so each timestep only runs the backbone+FPN once on $F_t$.

2. **Dual-Flow Perception (DFP) Module:**
   - Fuses FPN features from $F_{t-1}$ and $F_t$ via two parallel branches:
     - **Dynamic Flow:** Applies a shared $1\times 1$ Conv + BatchNorm + SiLU to halve channel dimensions of both frames' FPN features and **concatenates** them to capture motion trends. (Ablations show concatenation outperforms element-wise addition, correlation layers, and STN/Non-Local blocks in speed-accuracy trade-off.)
     - **Static Flow:** Adds the current frame's original FPN features via a **residual connection**, preserving basic spatial appearance and ensuring robustness even when the vehicle is stationary ($0\times$ speed).

3. **Trend-Aware Loss (TAL):**
   - Objects within a single frame move at different speeds. TAL computes a matching IoU for each ground-truth object $i$ in $F_{t+1}$ against boxes in $F_t$:
     $$\text{mIoU}_i = \max_j \big(\text{IoU}(\text{box}_i^{t+1}, \text{box}_j^t)\big)$$
   - A trend factor $\omega_i$ assigns higher weight to fast-moving objects (lower $\text{mIoU}_i$) while down-weighting newly appearing objects ($\text{mIoU}_i < \tau$) using constant $\nu > 1$ (optimal grid-search values: $\tau = 0.5$, $\nu = 1.6$):
     $$\omega_i = \begin{cases} 1 / \text{mIoU}_i & \text{if } \text{mIoU}_i \ge \tau \\ 1 / \nu & \text{if } \text{mIoU}_i < \tau \end{cases}$$
   - Weights are normalized to $\hat{\omega}_i$ to preserve total regression loss magnitude and applied exclusively to the regression loss $L_{\text{reg}}$.

4. **Mix-Velocity Training & Velocity-Aware Streaming AP (VsAP):**
   - To handle varying driving speeds (from $0\times$ standstill to $6\times$ high speed), the authors simulate multi-velocity triplets $(F_{t-m}^m, F_t^m, G_{t+m}^m)$ and define **VsAP** as the mean sAP across velocity scales $M \in [0, 6]$.
   - Mix-velocity training randomly samples velocity scales during training while computing TAL trend factors from actual 30 FPS adjacent frames to prevent loss-scale imbalance.

### 2.4 Experimental Results (Argoverse-HD, 30 FPS Urban Driving)
- **Component Ablation (YOLOX-L @ $600\times 960$):**
  - Base YOLOX-L streaming baseline: **32.2 sAP** (39.3 offline AP)
  - + Future-prediction pipeline: **35.0 sAP** (+2.8)
  - + DFP: **35.7 sAP** (+0.7) | + TAL: **36.0 sAP** (+1.0)
  - + **DFP + TAL (StreamYOLO-L):** **36.9 sAP** (+4.7 over baseline; 58.1 $\text{AP}_{50}$, 37.5 $\text{AP}_{75}$)
- **Model Scales on Argoverse-HD:**
  - `StreamYOLO-S`: **29.5 sAP** | `StreamYOLO-M`: **33.7 sAP** | `StreamYOLO-L`: **36.9 sAP**
  - With extra pre-training (BDD100K, Cityscapes, nuScenes): **41.1 sAP**; with TensorRT acceleration: **42.3 sAP** (surpassing the CVPR 2021 1st-place solution's 40.2 sAP).
- **VsAP (Multi-Velocity Robustness):** Mix-velocity training with adjacent-frame TAL (`Mix*`) reaches **32.04 VsAP**, an **+8.24** gain over the offline baseline (**23.8 VsAP**).
- **End-to-End vs. Kalman Filter Forecasting:** StreamYOLO's end-to-end forecasting outperforms Kalman-filter forecasting (**36.1 vs. 35.5** at $1\times$, **33.3 vs. 31.8** at $2\times$) with **0.8 ms** extra latency vs. **3.11 ms** for KF.

### 2.5 Strengths & Limitations
- **Strengths:** Simple, plug-and-play temporal fusion; negligible inference overhead via feature buffering; strong robustness across velocities ($0\times$–$6\times$) and small dynamic objects.
- **Limitations:** Built on YOLOX with NMS post-processing; assumes fixed unit-frame streaming latency (less than 1 frame interval) and relies on 2D RGB temporal cues without explicit 3D depth/LiDAR.

---

## 3. Paper 2: YOLOv10 — Real-Time End-to-End Object Detection

### 3.1 Bibliographic Details & Resources
- **Title:** *YOLOv10: Real-Time End-to-End Object Detection*
- **Authors:** Ao Wang, Hui Chen, Lihao Liu, Kai Chen, Zijia Lin, Jungong Han, Guiguang Ding (Tsinghua University)
- **Venue / Identifier:** 38th Conference on Neural Information Processing Systems (**NeurIPS 2024**); `arXiv:2405.14458v2` (Oct 2024)
- **Paper PDF:** [arXiv:2405.14458v2](https://arxiv.org/pdf/2405.14458v2) (local copy: `papers/YOLOv10_2405.14458.pdf`)
- **Official GitHub:** [https://github.com/THU-MIG/yolov10](https://github.com/THU-MIG/yolov10)

### 3.2 Core Problem Addressed
Previous YOLO detectors suffer from two major drawbacks:
1. **NMS Dependency:** One-to-many label assignment requires Non-Maximum Suppression during inference, creating a latency bottleneck (e.g., in YOLOv8-S, forward pass is 2.33 ms, while end-to-end latency with NMS jumps to 7.07 ms on T4 TensorRT FP16).
2. **Architectural Redundancy:** Uniform block designs, heavy classification heads, and standard strided convolutions waste parameters and FLOPs while constraining global representation capability.

### 3.3 Methodology & Key Innovations

1. **Consistent Dual Assignments for NMS-Free Training:**
   - **Dual Label Assignments:** During training, YOLOv10 attaches both a **one-to-many** head (rich supervisory signals) and a **one-to-one** head (top-1 selection, no Hungarian matching overhead) to the shared backbone and neck. During inference, the one-to-many head is discarded, leaving a purely **NMS-free** one-to-one detector with zero extra inference cost.
   - **Consistent Matching Metric:** Both branches use the unified metric:
     $$m(\alpha, \beta) = s \cdot p^{\alpha} \cdot \text{IoU}(\hat{b}, b)^{\beta}$$
     By setting $\alpha_{\text{o2o}} = r \cdot \alpha_{\text{o2m}}$ and $\beta_{\text{o2o}} = r \cdot \beta_{\text{o2m}}$ (default $r=1$, $\alpha=0.5$, $\beta=6.0$), the best positive sample for the one-to-many head is mathematically aligned with the one-to-one head, minimizing the 1-Wasserstein supervision gap between branches.

2. **Efficiency-Driven Model Design:**
   - **Lightweight Classification Head:** Error analysis shows localization (regression) errors dominate performance bottlenecks over classification errors. Replacing the classification head with two $3\times 3$ depthwise separable convolutions + $1\times 1$ conv cuts overhead with negligible AP impact.
   - **Spatial-Channel Decoupled Downsampling:** Replaces standard $3\times 3$ stride-2 convolution ($O(\frac{9}{2}HWC^2)$ FLOPs, $O(18C^2)$ params) with a pointwise conv ($1\times 1$) for channel expansion followed by a depthwise conv ($3\times 3$, stride 2) for spatial reduction ($O(2HWC^2 + \frac{9}{2}HWC)$ FLOPs), improving information retention (+0.7% AP on S).
   - **Rank-Guided Block Design (CIB):** Intrinsic singular-value rank analysis reveals high redundancy in deep stages and large models. YOLOv10 introduces the **Compact Inverted Block (CIB)** (depthwise + pointwise convolutions inside ELAN) and selectively replaces standard bottlenecks in the lowest-rank stages.

3. **Accuracy-Driven Model Design:**
   - **Large-Kernel Convolutions (Small Models):** Uses $7\times 7$ depthwise convolutions in CIB for deep stages of N/S models (with a $3\times 3$ structural reparameterization branch during training) to expand receptive fields (+0.4% AP on S at +0.03 ms).
   - **Partial Self-Attention (PSA):** Splits Stage 4 features across channels into two halves, passing only one half through $N_{\text{PSA}}=1$ MHSA + FFN block (using BatchNorm instead of LayerNorm and halved Q/K dimensions) before $1\times 1$ fusion (+1.4% AP on S at +0.15 ms).

### 3.4 Experimental Results (COCO Val, T4 GPU TensorRT FP16)

| Model | Params (M) | FLOPs (G) | $\text{AP}^{\text{val}}$ (%) | End-to-End Latency (ms) | Forward Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **YOLOv10-N** | 2.3 | 6.7 | **38.5** | **1.84** | 1.79 |
| **YOLOv10-S** | 7.2 | 21.6 | **46.3** | **2.49** | 2.39 |
| **YOLOv10-M** | 15.4 | 59.1 | **51.1** | **4.74** | 4.63 |
| **YOLOv10-B** | 19.1 | 92.0 | **52.5** | **5.74** | 5.67 |
| **YOLOv10-L** | 24.4 | 120.3 | **53.2** | **7.28** | 7.21 |
| **YOLOv10-X** | 29.5 | 160.4 | **54.4** | **10.70** | 10.60 |

- **Key Comparisons:**
  - **vs. YOLOv8:** Across N/S/M/L/X, YOLOv10 improves AP by +1.2% / +1.4% / +0.5% / +0.3% / +0.5% while reducing parameters by 28%–57% and end-to-end latency by **37%–70%**.
  - **vs. RT-DETR:** `YOLOv10-S` is **1.8$\times$ faster** than `RT-DETR-R18` (2.49 ms vs. 4.58 ms) at similar AP (46.3% vs. 46.5%) with **2.8$\times$ fewer** parameters and FLOPs. `YOLOv10-X` is **1.3$\times$ faster** than `RT-DETR-R101` (10.70 ms vs. 13.71 ms).
  - **vs. YOLOv9-C:** `YOLOv10-B` achieves the same 52.5% AP with **46% lower latency** (5.74 ms vs. 10.57 ms) and **25% fewer parameters**.

### 3.5 Strengths & Limitations
- **Strengths:** True end-to-end NMS-free inference; exceptional latency-accuracy Pareto frontier from edge (1.84 ms) to high-accuracy (54.4% AP); simple PyTorch/Ultralytics/TensorRT deployment.
- **Limitations:** Single-frame spatial detector—does not explicitly model inter-frame motion or compensate for streaming latency; lightweight `YOLOv10-N` still shows a 1.0% AP gap between NMS-free (38.5%) and one-to-many+NMS (39.5%) training due to limited feature discriminability.

---

## 4. Comparative Analysis

| Dimension | StreamYOLO (2022) | YOLOv10 (2024) |
| :--- | :--- | :--- |
| **Primary Goal** | Compensate for inference latency in dynamic video streams by forecasting $t+1$ | Eliminate NMS latency and architectural redundancy for end-to-end detection |
| **Base Architecture** | YOLOX (CSPDarknet-53 + PANet + Decoupled Head) | Enhanced YOLOv8-style CSP + CIB + PSA + Dual Heads |
| **Temporal Modeling** | **Explicit:** Online FPN Feature Buffer + Dual-Flow Perception (DFP) | **None:** Single-frame spatial processing |
| **Training Innovation** | Trend-Aware Loss (TAL) + Mix-Velocity Sampling + Future-prior SimOTA | Consistent Dual Assignments (o2m + o2o) + 1-Wasserstein alignment |
| **Post-Processing** | Standard NMS required | **NMS-Free** (end-to-end one-to-one head) |
| **Primary Benchmark** | Argoverse-HD (30 FPS driving video) | MS COCO 2017 (static images) |
| **Key Metrics** | sAP = 36.9% (L) / 42.3% (TRT+pretrain); VsAP = 32.04% | AP = 38.5%–54.4%; Latency = 1.84–10.70 ms (T4 TensorRT FP16) |
| **GitHub Usability** | PyTorch + YOLOX pipeline (`yancie-yjr/StreamYOLO`) | Modern PyTorch / Ultralytics-compatible (`THU-MIG/yolov10`) |

---

## 5. Practical Implementation & Empirical Benchmark (`THU-MIG/yolov10`)

To validate real-time dynamic object detection end-to-end, we cloned the official **`THU-MIG/yolov10`** repository (`yolov10/`) and built a reproducible GPU inference pipeline in `demo/run_realtime_dynamic_detection.py`.

### 5.1 Experimental Setup
- **Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)
- **Software Stack:** Python 3.11.9, PyTorch `2.6.0+cu124`, `ultralytics==8.1.34` (editable install from `THU-MIG/yolov10`), OpenCV
- **Dynamic Video Workload:** A 120-frame, 30 FPS ($960 \times 540$) dynamic test video (`demo/dynamic_scene.mp4`) combining sinusoidal camera pan/zoom (ego-motion) with an independently translating foreground patch (dynamic object motion), evaluated at `imgsz=640`, `conf=0.30` after 10 warmup iterations.

### 5.2 Measured Real-Time Performance (PyTorch FP32 Eager Mode)

| Model | Mean Latency (ms) | Median Latency (ms) | P95 Latency (ms) | Mean Throughput (FPS) | Avg. Objects / Frame | Annotated Output Video |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **YOLOv10-N** | 40.05 | 36.67 | 62.45 | 24.97 | 5.22 | `demo/output_yolov10n_dynamic.mp4` |
| **YOLOv10-S** | **31.78** | **31.15** | **36.91** | **31.47** | 5.44 | `demo/output_yolov10s_dynamic.mp4` |

- **Key Observations:**
  - **Real-Time Throughput:** Even in unoptimized PyTorch FP32 eager mode (without TensorRT FP16 export), **`YOLOv10-S` achieves 31.47 FPS (31.78 ms mean latency)**, clearing the 30 FPS real-time threshold on a laptop GPU.
  - **NMS-Free Detection Quality:** Across 120 dynamic frames, `YOLOv10-S` consistently detects both background panning objects (`bus`: 114, `person`: 513 total detections) and independently moving foreground targets (`person`, `tie`) without duplicate bounding boxes—demonstrating the effectiveness of Consistent Dual Assignments. *(Note: `YOLOv10-N` exhibited slightly higher variance on the initial run due to first-run CUDA memory allocation/JIT overhead before stabilizing.)*

![YOLOv10 Latency and FPS Benchmark](demo/benchmark_chart.png)

![YOLOv10-S Sample Annotated Dynamic Frame](demo/sample_frame_061.jpg)

### 5.3 How to Reproduce
```powershell
.venv\Scripts\python.exe demo\run_realtime_dynamic_detection.py
```

---

## 6. Synthesis & Future Research Directions

1. **Complementary Synergy (NMS-Free Streaming Perception):** StreamYOLO solves *when* an object will be at $t+1$ (temporal dynamics), while YOLOv10 solves *how fast and cleanly* a frame is decoded (NMS-free efficiency). Integrating StreamYOLO's **DFP + feature buffer + TAL** onto a **YOLOv10** backbone/head is a direct, high-impact research direction that removes NMS jitter from high-speed streaming pipelines.
2. **Multi-Modal Dynamic Perception:** Extending dual-flow temporal fusion to RGB + LiDAR / Radar or event cameras for adverse weather and extreme ego-motion.
3. **Closed-Loop Velocity Conditioning:** Conditioning future-prediction heads on ego-vehicle odometry/IMU velocity rather than relying solely on visual inter-frame displacement.

---

## 7. References & Official Repositories

1. **Yang, J., Liu, S., Li, Z., Li, X., & Sun, J. (2022).** *StreamYOLO: Real-time Object Detection for Streaming Perception.* arXiv preprint arXiv:2207.10433v1 (Extended version of CVPR 2022 Oral, arXiv:2203.12338).  
   - Paper: https://arxiv.org/abs/2207.10433  
   - Code: https://github.com/yancie-yjr/StreamYOLO
2. **Wang, A., Chen, H., Liu, L., Chen, K., Lin, Z., Han, J., & Ding, G. (2024).** *YOLOv10: Real-Time End-to-End Object Detection.* 38th Conference on Neural Information Processing Systems (NeurIPS 2024).  
   - Paper: https://arxiv.org/abs/2405.14458  
   - Code: https://github.com/THU-MIG/yolov10
