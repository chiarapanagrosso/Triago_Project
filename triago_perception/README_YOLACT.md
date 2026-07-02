# YOLACT-Based Perception Pipeline

## Overview

This module implements a learning-based perception pipeline inspired by the vision
system described in Section C of:

> **"Target-Referred DMPs for Learning Bimanual Tasks from Shared-Autonomy
> Telemanipulation"** (Amadio et al., IEEE-RAS Humanoids 2022)

The pipeline replaces (or complements) the existing PCL-only `tabletop_perception_node`
with instance segmentation using **YOLACT**, enabling:

- **Class-aware detection**: Distinguish targets from obstacles by learned appearance
- **Precise masks**: Pixel-accurate segmentation instead of geometric clustering
- **Robust pose estimation**: Mask-depth fusion + RANSAC upper-face isolation
- **Same downstream interface**: Publishes to the same topics consumed by the CBF
  and QP controller

## Detector Backends

The node supports three interchangeable detection backends, selected via the
`detector_backend` parameter. The 3D pipeline (depth fusion, upper-face
isolation, OBB, tracking, publishing) is identical regardless of backend.

| Backend | Training needed? | Setup time | Accuracy | Use when |
|---------|------------------|------------|----------|----------|
| `yoloe` | **No** (zero-shot) | Minutes | Moderate | Quick experiments, prototyping |
| `yolact` | Yes (~100 imgs/class) | A day+ | High | Final production system |
| `color` | No | Instant | Low | Pipeline testing / no model |

### YOLOE Zero-Shot (recommended starting point)

YOLOE is an open-vocabulary segmentation model: you simply **name the objects
you expect on the table** in plain English, and it detects them without any
training or dataset labeling.

Configure your objects in `config/yolact_perception.yaml`:

```yaml
detector_backend: 'yoloe'

yoloe_prompts:
  - 'cardboard box'
  - 'plastic envelope'
  - 'valve'
  - 'bottle'        # add as many object types as you like

target_class_names:
  - 'cardboard box' # which of the above is the manipulation target
```

Every entry in `yoloe_prompts` becomes a detectable class. Anything listed in
`target_class_names` is treated as a manipulation target (publishes a target
pose); everything else is treated as an obstacle for the CBF safety layer.

Install the dependency and launch:

```bash
pip install ultralytics

ros2 launch triago_perception yolact_perception.launch.py \
    detector_backend:=yoloe
```

The YOLOE model weights download automatically on first run. Choose the model
size in the config (`yoloe_model`): `yoloe-11s-seg.pt` (fast, CPU-friendly) up
to `yoloe-11l-seg.pt` (most accurate, needs GPU).

> Note: zero-shot accuracy is generally lower than a fine-tuned model. If YOLOE
> isn't reliable enough for your objects, switch to the `yolact` backend (or a
> fine-tuned YOLO model) using the training workflow below.

### Testing YOLOE on a saved image (before using the robot)

Use the standalone tester to verify detection and tune your prompts offline -
no ROS, no robot required. Just a saved image from the camera.

```bash
pip install ultralytics opencv-python numpy

# Run detection on a saved image
python3 scripts/test_yoloe_image.py --image table.jpg \
    --prompts "cardboard box" "plastic envelope" "valve"
```

It prints what it found (with confidence scores) and writes an annotated image
(`table_yoloe.jpg`) showing the masks and boxes. Iterate on the prompt wording
and `--conf` threshold until detection is reliable, then copy the working
prompts into `yoloe_prompts` in the config.

Useful options:

```bash
# Lower the confidence threshold to catch more objects
python3 scripts/test_yoloe_image.py -i table.jpg -p "valve" --conf 0.15

# Use a larger (more accurate) model
python3 scripts/test_yoloe_image.py -i table.jpg -p "box" -m yoloe-11l-seg.pt

# Run on CPU (no GPU available)
python3 scripts/test_yoloe_image.py -i table.jpg -p "mug" --device cpu
```

## Architecture

```
RGB Image ─────────┐
                    ├──► YOLACT Segmentation ──► Per-object Binary Masks
Depth Image ───────┘          │
                              ▼
                    Mask × Depth ──► 3D Point Cloud (per object)
                              │
                              ▼
                    RANSAC Upper-Face Isolation
                              │
                              ▼
                    PCA-based OBB + Pose Estimation
                              │
                              ▼
              ┌───────────────┴───────────────┐
              ▼                               ▼
    /perception/bounding_boxes      /perception/target_pose
       (MarkerArray)                    (PoseStamped)
```

## Pipeline Steps (following the paper)

### 1. RGB Object Segmentation (Paper C.1)

YOLACT provides real-time instance segmentation, outputting per-object binary masks
and class labels. The model is trained on a small dataset (~100 images per class)
of the specific objects to manipulate.

### 2. 3D Point Cloud Generation (Paper C.2)

The RGB and depth images are element-wise multiplied with the detection mask to
construct a point cloud for each detected object. Camera intrinsics (from the
`/camera_info` topic) are used for back-projection.

### 3. Upper Face Isolation (Paper C.2)

A RANSAC plane segmentation algorithm isolates the upper face of each object,
filtering out noise from camera artifacts and environmental disturbances.

### 4. Bounding Box and Pose Computation (Paper C.2)

A Z-aligned PCA (2D principal component analysis in the XY plane) computes the
oriented bounding box. The object frame (Psi_phi) is positioned on the bounding
box centroid and aligned with its principal axes.

## Computational Considerations for Onboard Deployment

### Can this run on the robot's onboard computer?

**Yes**, with the following considerations:

| Hardware | Inference Speed | Notes |
|----------|----------------|-------|
| NVIDIA Jetson AGX Orin | ~15-30 FPS | Best option for onboard GPU inference |
| NVIDIA Jetson Xavier NX | ~10-15 FPS | Good for 5 Hz processing rate |
| Intel NUC (i7, no GPU) | ~3-5 FPS (CPU) | Viable at reduced rate (2-3 Hz) |
| TIAGo onboard (i5/i7) | ~2-4 FPS (CPU) | Use CPU mode, 2-3 Hz rate |

### Optimization Strategies

1. **ONNX Runtime**: The node uses ONNX Runtime with CUDA provider when available,
   falling back to CPU. This gives near-optimal performance without PyTorch overhead.

2. **Processing Rate Control**: The node runs detection at a configurable rate
   (default 5 Hz), independent of camera FPS. This prevents CPU saturation.

3. **Lightweight Backbone**: YOLACT uses a ResNet-50/101 backbone. For constrained
   hardware, consider:
   - YOLACT with MobileNetV2 backbone (~2x faster)
   - Using FP16 quantization (halves memory, ~1.5x faster on GPU)
   - TensorRT optimization for NVIDIA hardware (~2-3x faster)

4. **Fallback Mode**: When no GPU or model is available, the node automatically
   uses color-based segmentation (zero deep-learning overhead).

### Memory Requirements

- YOLACT ResNet-50: ~150 MB GPU memory (FP32), ~80 MB (FP16)
- YOLACT ResNet-101: ~250 MB GPU memory (FP32), ~130 MB (FP16)
- Point cloud processing: ~50-100 MB RAM per frame

## Installation

### Dependencies

```bash
# Core ROS2 dependencies (should already be installed)
sudo apt install ros-${ROS_DISTRO}-cv-bridge ros-${ROS_DISTRO}-image-transport

# Python dependencies
pip3 install opencv-python numpy

# ONNX Runtime (choose one):
pip3 install onnxruntime-gpu   # For NVIDIA GPU systems
pip3 install onnxruntime       # For CPU-only systems
```

### Build

```bash
cd ~/catkin_ws  # or your colcon workspace
colcon build --packages-select triago_perception
source install/setup.bash
```

## Usage

### Launch (with YOLACT model)

```bash
ros2 launch triago_perception yolact_perception.launch.py \
    model_path:=/path/to/yolact_model.onnx
```

### Launch (color segmentation fallback, no model needed)

```bash
ros2 launch triago_perception yolact_perception.launch.py
```

### Launch (CPU-only, no GPU)

```bash
ros2 launch triago_perception yolact_perception.launch.py \
    model_path:=/path/to/yolact_model.onnx \
    use_gpu:=false
```

### Launch alongside original PCL node (hybrid mode)

You can run both nodes simultaneously for comparison:

```bash
# Terminal 1: Original PCL-based node
ros2 launch triago_perception perception.launch.py

# Terminal 2: YOLACT-based node (will use different node name)
ros2 launch triago_perception yolact_perception.launch.py
```

## Training a Custom YOLACT Model

### Dataset Preparation

Following the paper's approach, you need ~100 labeled images per object class:

1. **Capture images** of your target objects in various poses on the worktable
   using the robot's head camera:
   ```bash
   # Record RGB images from camera topic
   ros2 run image_transport republish raw --ros-args \
       -r in:=/camera_head_camera_rgbd/rgb/image_raw \
       -r out:=/camera_save/image
   ```

2. **Label images** using annotation tools:
   - [LabelMe](https://github.com/wkentaro/labelme) (polygon annotations)
   - [CVAT](https://github.com/opencv/cvat) (web-based, team collaboration)
   - Export in COCO format (required by YOLACT)

3. **Organize dataset** in COCO format:
   ```
   dataset/
   ├── train/
   │   ├── images/
   │   └── annotations.json
   └── val/
       ├── images/
       └── annotations.json
   ```

### Training

```bash
# Clone YOLACT repository
git clone https://github.com/dbolya/yolact.git
cd yolact

# Train on custom dataset (see YOLACT docs for config)
python train.py --config=custom_config \
    --batch_size=8 \
    --num_workers=4

# Export to ONNX for deployment
python export_onnx.py --trained_model=weights/best.pth \
    --output=yolact_custom.onnx
```

### Alternative: Using YOLOv8-seg (simpler training)

For easier training with similar results, consider Ultralytics YOLOv8-seg:

```bash
pip install ultralytics

# Train
yolo segment train data=custom_dataset.yaml model=yolov8n-seg.pt epochs=100

# Export to ONNX
yolo export model=runs/segment/train/weights/best.pt format=onnx
```

Note: The node's ONNX parsing may need adjustment for different model architectures.
The output tensor layout varies between YOLACT and YOLOv8-seg.

## Configuration

All parameters are in `config/yolact_perception.yaml`. Key parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_path` | `''` | Path to ONNX model (empty = fallback) |
| `use_gpu` | `true` | Enable CUDA inference |
| `confidence_threshold` | `0.5` | Min detection confidence |
| `processing_rate` | `5.0` | Hz, pipeline execution rate |
| `target_class_names` | `['target_object']` | Classes treated as targets |
| `use_upper_face_isolation` | `true` | RANSAC plane filter |
| `max_unseen_frames` | `10` | Tracking persistence (frames) |
| `dimension_hysteresis` | `true` | OBB can only grow |

## Comparison with Original PCL Node

| Feature | PCL Node | YOLACT Node |
|---------|----------|-------------|
| Detection method | Geometric clustering | Learned segmentation |
| Object classification | Height-based heuristic | Semantic class labels |
| Requires training | No | Yes (~100 images/class) |
| Handles clutter | Limited | Better (instance-aware) |
| Computational cost | Low (C++ PCL) | Medium (Python + ONNX) |
| Works without model | N/A | Yes (color fallback) |
| Orientation accuracy | PCA on full cloud | PCA on upper face |

## References

- Amadio, F. et al. "Target-Referred DMPs for Learning Bimanual Tasks from
  Shared-Autonomy Telemanipulation." IEEE-RAS Humanoids, 2022.
- Bolya, D. et al. "YOLACT++: Better Real-time Instance Segmentation."
  IEEE TPAMI, 2020.
