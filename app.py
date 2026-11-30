"""Firearm detection demo — YOLOv11 trained on 16,606 images (mAP@50 95.6%).

The model is loaded once at startup. If it fails to load, the app fails loudly
instead of drawing fake boxes: a demo that pretends to detect is worse than one
that shows an error.
"""

import os
import tempfile
import time

import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp")

MODEL_PATH = "best-det.pt"
IMGSZ = 640
DEVICE = "cpu"

try:
    model = YOLO(MODEL_PATH)
    print("model loaded:", model.names)
except Exception as exc:  # noqa: BLE001
    raise RuntimeError(f"Could not load {MODEL_PATH}: {exc}") from exc

# The exported weights label class 3 as "riffle"; normalise it for display.
CLASS_NAMES = {int(k): ("rifle" if str(v) == "riffle" else str(v)) for k, v in model.names.items()}
stop_requested = False


def _rows(result) -> list[list]:
    out = []
    for box in result.boxes:
        cls_id = int(box.cls)
        conf = float(box.conf)
        x1, y1, x2, y2 = (round(v, 1) for v in box.xyxy[0].tolist())
        out.append([CLASS_NAMES.get(cls_id, str(cls_id)), round(conf, 3), f"{x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}"])
    out.sort(key=lambda row: -row[1])
    return out


def detect_image(image: np.ndarray, confidence: float):
    if image is None:
        raise gr.Error("Upload an image first.")
    started = time.perf_counter()
    result = model.predict(image, conf=confidence, imgsz=IMGSZ, device=DEVICE, verbose=False)[0]
    annotated = result.plot()[:, :, ::-1]  # BGR -> RGB for Gradio
    elapsed = (time.perf_counter() - started) * 1000
    rows = _rows(result)
    summary = f"{len(rows)} object(s) detected in {elapsed:.0f} ms on CPU"
    return annotated, rows, summary


def detect_video(video_path: str, confidence: float, progress=gr.Progress()):
    global stop_requested
    stop_requested = False

    if not video_path:
        raise gr.Error("Upload a video first.")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise gr.Error("Could not open that video file.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    output = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    output.close()
    writer = cv2.VideoWriter(output.name, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    frames = 0
    detected_frames = 0
    max_in_frame = 0
    inference_ms = 0.0
    samples = []

    while cap.isOpened() and not stop_requested:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1

        if frames % 2 == 0:  # every other frame keeps CPU inference usable
            started = time.perf_counter()
            result = model.predict(frame, conf=confidence, imgsz=IMGSZ, device=DEVICE, verbose=False)[0]
            inference_ms += (time.perf_counter() - started) * 1000
            count = len(result.boxes)
            max_in_frame = max(max_in_frame, count)
            detected_frames += int(count > 0)
            if count and len(samples) < 6 and frames % 60 == 0:
                samples.append(result.plot()[:, :, ::-1])
            writer.write(result.plot())
        else:
            writer.write(frame)

        if total:
            progress(min(frames / total, 1.0), desc="Detecting")

    cap.release()
    writer.release()

    processed = max(frames // 2, 1)
    stats = (
        f"frames: {frames}\n"
        f"frames with detections: {detected_frames}\n"
        f"max objects in one frame: {max_in_frame}\n"
        f"avg inference: {inference_ms / processed:.0f} ms/frame (CPU)"
    )
    return output.name, samples[:1] if samples else None, stats


def request_stop():
    global stop_requested
    stop_requested = True
    return "stopping after the current frame…"


with gr.Blocks(title="Firearm Detection — YOLOv11") as demo:
    gr.Markdown(
        """
        # Firearm detection — YOLOv11
        Trained on 16,606 images (14,184 train / 1,285 val / 1,137 test) for four classes:
        gun, knife, rifle, shotgun. mAP@50 **95.6%**, precision **93.3%**, recall **90.2%**.

        Images are fast; video runs on CPU and is slow by design.
        """
    )

    with gr.Tab("Image"):
        with gr.Row():
            with gr.Column():
                image_in = gr.Image(type="numpy", label="Image")
                conf_img = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Confidence threshold")
                run_img = gr.Button("Detect", variant="primary")
            with gr.Column():
                image_out = gr.Image(label="Detections")
                table_out = gr.Dataframe(
                    headers=["class", "confidence", "x1,y1,x2,y2"], label="Objects", wrap=True
                )
                text_out = gr.Textbox(label="Summary")
        run_img.click(detect_image, [image_in, conf_img], [image_out, table_out, text_out])

    with gr.Tab("Video"):
        with gr.Row():
            with gr.Column():
                video_in = gr.Video(sources=["upload"], label="Video")
                conf_vid = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Confidence threshold")
                with gr.Row():
                    run_vid = gr.Button("Detect", variant="primary")
                    stop_vid = gr.Button("Stop")
            with gr.Column():
                video_out = gr.Video(label="Annotated video")
                frame_out = gr.Image(label="Sample frame")
                stats_out = gr.Textbox(label="Statistics", lines=5)
        run_vid.click(detect_video, [video_in, conf_vid], [video_out, frame_out, stats_out])
        stop_vid.click(request_stop, None, stats_out)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)