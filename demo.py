#!/usr/bin/env python3
"""Run firearm detection on an image, a video file, a webcam or an RTSP stream.

Examples:
    python demo.py --source samples/rifle.jpg --save out.jpg
    python demo.py --source clip.mp4 --save out.mp4
    python demo.py --source rtsp://user:pass@192.168.1.10:554/stream
    python demo.py --source 0                     # first webcam
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
from ultralytics import YOLO

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# The exported weights label class 3 as "riffle"; show it correctly.
DISPLAY_NAMES = {"riffle": "rifle"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="image path, video path, RTSP URL, or camera index")
    parser.add_argument("--weights", default="best-det.pt", help="path to the YOLO weights (default: best-det.pt)")
    parser.add_argument("--conf", type=float, default=0.5, help="confidence threshold (default: 0.5)")
    parser.add_argument("--save", help="write the annotated result here (image or mp4)")
    parser.add_argument("--show", action="store_true", help="display a window (needs a desktop session)")
    return parser.parse_args()


def label_for(model: YOLO, class_id: int) -> str:
    name = str(model.names.get(class_id, class_id))
    return DISPLAY_NAMES.get(name, name)


def annotate(model: YOLO, frame, conf: float):
    result = model.predict(frame, conf=conf, imgsz=640, verbose=False)[0]
    annotated = result.plot()
    for box in result.boxes:
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        text = f"{label_for(model, int(box.cls))} {float(box.conf):.2f}"
        cv2.putText(annotated, text, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return annotated, len(result.boxes)


def run_image(model: YOLO, path: str, conf: float, save: str | None, show: bool) -> int:
    frame = cv2.imread(path)
    if frame is None:
        print(f"error: cannot read image {path}", file=sys.stderr)
        return 1
    annotated, count = annotate(model, frame, conf)
    print(f"{count} detection(s)")
    if save:
        os.makedirs(os.path.dirname(os.path.abspath(save)), exist_ok=True)
        cv2.imwrite(save, annotated)
        print(f"saved {save}")
    if show:
        cv2.imshow("firearm detection", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def run_stream(model: YOLO, source, conf: float, save: str | None, show: bool) -> int:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"error: cannot open source {source}", file=sys.stderr)
        return 1

    writer = None
    if save:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    frames = 0
    detections = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, count = annotate(model, frame, conf)
            frames += 1
            detections += count
            if writer:
                writer.write(annotated)
            if show:
                cv2.imshow("firearm detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer:
            writer.release()
            print(f"saved {save}")
        if show:
            cv2.destroyAllWindows()

    print(f"frames: {frames}, detections: {detections}")
    return 0


def main() -> int:
    args = parse_args()
    if not os.path.exists(args.weights):
        print(f"error: weights not found at {args.weights}", file=sys.stderr)
        return 1

    model = YOLO(args.weights)

    source: str | int = args.source
    if args.source.isdigit():
        source = int(args.source)

    if isinstance(source, str) and os.path.splitext(source)[1].lower() in IMAGE_EXTENSIONS:
        return run_image(model, source, args.conf, args.save, args.show)
    return run_stream(model, source, args.conf, args.save, args.show)


if __name__ == "__main__":
    raise SystemExit(main())
