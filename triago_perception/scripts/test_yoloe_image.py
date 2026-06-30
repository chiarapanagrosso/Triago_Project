#!/usr/bin/env python3
"""
Standalone YOLOE tester - run zero-shot detection on a saved image.

This script is INDEPENDENT of ROS. Use it to quickly verify that YOLOE
detects your objects and to tune your text prompts BEFORE wiring the
detector into the full robot stack.

Requirements:
    pip install ultralytics opencv-python numpy

Basic usage:
    python3 test_yoloe_image.py --image table.jpg \
        --prompts "cardboard box" "plastic envelope" "valve"

Tune confidence / model size:
    python3 test_yoloe_image.py --image table.jpg \
        --prompts "cardboard box" "valve" \
        --conf 0.15 --model yoloe-11m-seg.pt

Run on CPU (no GPU):
    python3 test_yoloe_image.py --image table.jpg \
        --prompts "bottle" "mug" --device cpu

The script prints what it found and writes an annotated image
(default: <image>_yoloe.jpg) with masks, boxes, labels and scores.
"""

import argparse
import os
import sys

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description='Standalone YOLOE zero-shot detection tester.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--image', '-i', required=True,
        help='Path to the input image (jpg/png).')
    parser.add_argument(
        '--prompts', '-p', required=True, nargs='+',
        help='Object names to detect (space-separated). '
             'Wrap multi-word names in quotes, e.g. "cardboard box".')
    parser.add_argument(
        '--model', '-m', default='yoloe-11s-seg.pt',
        help='YOLOE model file (auto-downloaded on first use). '
             'Options: yoloe-11s/m/l-seg.pt (small=fast, large=accurate).')
    parser.add_argument(
        '--conf', '-c', type=float, default=0.25,
        help='Confidence threshold (0.0-1.0). Lower = more detections.')
    parser.add_argument(
        '--device', '-d', default='cuda',
        help="Compute device: 'cuda' for GPU or 'cpu'.")
    parser.add_argument(
        '--output', '-o', default=None,
        help='Output annotated image path. '
             'Default: <image>_yoloe.<ext>')
    parser.add_argument(
        '--show', action='store_true',
        help='Display the annotated image in a window (needs a GUI).')
    return parser.parse_args()


def load_model(model_name, prompts, device):
    """Load YOLOE and register the text prompts as the detection vocabulary."""
    try:
        from ultralytics import YOLOE
    except ImportError:
        print('ERROR: ultralytics is not installed.\n'
              '       Install it with:  pip install ultralytics',
              file=sys.stderr)
        sys.exit(1)

    print(f'Loading YOLOE model: {model_name} ...')
    model = YOLOE(model_name)

    # Register the prompts. This is what makes the model "see" exactly
    # the objects you name.
    model.set_classes(prompts, model.get_text_pe(prompts))

    # Try the requested device, fall back to CPU on failure.
    try:
        model.to(device)
    except Exception as e:
        print(f'WARNING: could not use device "{device}" ({e}). '
              f'Falling back to CPU.')
        device = 'cpu'

    print(f'Model ready on device: {device}')
    print(f'Detecting object types: {prompts}\n')
    return model, device


def random_color(seed):
    """Deterministic distinct BGR color per class index."""
    rng = np.random.default_rng(seed + 1)
    return tuple(int(c) for c in rng.integers(60, 256, size=3))


def annotate(image, result, prompts):
    """Draw masks, boxes, and labels onto a copy of the image."""
    annotated = image.copy()
    h, w = image.shape[:2]

    if result.boxes is None or len(result.boxes) == 0:
        return annotated, []

    cls = result.boxes.cls.cpu().numpy().astype(int)
    conf = result.boxes.conf.cpu().numpy()
    xyxy = result.boxes.xyxy.cpu().numpy()

    masks_np = None
    if result.masks is not None:
        masks_np = result.masks.data.cpu().numpy()

    found = []
    for i in range(len(cls)):
        class_id = int(cls[i])
        name = prompts[class_id] if class_id < len(prompts) else str(class_id)
        score = float(conf[i])
        found.append((name, score))
        color = random_color(class_id)

        # Mask overlay (semi-transparent)
        if masks_np is not None and i < len(masks_np):
            mask_i = masks_np[i]
            if mask_i.shape[:2] != (h, w):
                mask_i = cv2.resize(mask_i, (w, h),
                                    interpolation=cv2.INTER_LINEAR)
            binary = mask_i > 0.5
            overlay = annotated.copy()
            overlay[binary] = color
            cv2.addWeighted(overlay, 0.4, annotated, 0.6, 0, annotated)

        # Bounding box + label
        x1, y1, x2, y2 = xyxy[i].astype(int)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f'{name}: {score:.2f}'
        (tw, th), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
        cv2.putText(annotated, label, (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    return annotated, found


def main():
    args = parse_args()

    # Validate input image
    if not os.path.isfile(args.image):
        print(f'ERROR: image not found: {args.image}', file=sys.stderr)
        sys.exit(1)

    image = cv2.imread(args.image)
    if image is None:
        print(f'ERROR: could not read image: {args.image}', file=sys.stderr)
        sys.exit(1)

    # Clean prompts (drop empties)
    prompts = [p.strip() for p in args.prompts if p and p.strip()]
    if not prompts:
        print('ERROR: no valid prompts provided.', file=sys.stderr)
        sys.exit(1)

    model, device = load_model(args.model, prompts, args.device)

    # Run inference
    results = model.predict(
        image, conf=args.conf, verbose=False, device=device)

    if not results:
        print('No results returned by the model.')
        sys.exit(0)

    annotated, found = annotate(image, results[0], prompts)

    # Report findings
    if found:
        print(f'Detected {len(found)} object(s):')
        for name, score in sorted(found, key=lambda x: -x[1]):
            print(f'  - {name:<25} confidence={score:.2f}')
    else:
        print('No objects detected. Try:')
        print('  - lowering --conf (e.g. 0.15 or 0.10)')
        print('  - rephrasing prompts (more/less specific)')
        print('  - a larger model (--model yoloe-11l-seg.pt)')

    # Determine output path
    if args.output:
        out_path = args.output
    else:
        base, ext = os.path.splitext(args.image)
        out_path = f'{base}_yoloe{ext}'

    cv2.imwrite(out_path, annotated)
    print(f'\nAnnotated image saved to: {out_path}')

    if args.show:
        cv2.imshow('YOLOE detections', annotated)
        print('Press any key in the image window to close.')
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
