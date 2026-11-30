import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt
import time
import tempfile
import os
import gradio as gr
from typing import List, Tuple
import io
import warnings

# Suppress unnecessary warnings
warnings.filterwarnings('ignore')

# Set environment variable to avoid config write warnings
os.environ['YOLO_CONFIG_DIR'] = '/tmp'

# Load YOLO model
try:
    model = YOLO('best-det.pt')  # You'll need to upload this file to your HF Space
    model.overrides['conf'] = 0.5
    model.overrides['iou'] = 0.45
    model.overrides['agnostic_nms'] = True
    model.overrides['max_det'] = 1000
    model.model.names = {0: 'knife', 1: 'gun', 2: 'shotgun', 3: 'riffle'}
    print("✅ Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    # Create a dummy model for demonstration if the real one isn't available
    model = None

WEAPON_COLOR = (255, 0, 0)
TEXT_COLOR = (255, 255, 255)
BOX_THICKNESS = 2
FONT_SCALE = 0.7
FONT_THICKNESS = 2

class_names = {0: 'knife', 1: 'gun', 2: 'shotgun', 3: 'riffle'} if model is None else model.names

# Global variable to control video processing
stop_processing = False

def optimized_draw_boxes(image, boxes):
    """Vectorized drawing for better performance"""
    img = image.copy()
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
        conf = float(box.conf)
        class_id = int(box.cls)
        name = class_names.get(class_id, f'class_{class_id}')

        cv2.rectangle(img, (x1, y1), (x2, y2), WEAPON_COLOR, BOX_THICKNESS)
        
        label = f"{name} {conf:.2f}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS)
        
        cv2.rectangle(img, (x1, y1 - h - 10), (x1 + w, y1), WEAPON_COLOR, -1)
        cv2.putText(img, label, (x1, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, TEXT_COLOR, FONT_THICKNESS)
    return img

def demo_detection(image, confidence=0.5):
    """Demo function for when model is not available"""
    img = image.copy()
    h, w = img.shape[:2]
    
    # Draw some demo bounding boxes
    cv2.rectangle(img, (w//4, h//4), (w//4 + 200, h//4 + 100), WEAPON_COLOR, BOX_THICKNESS)
    label = "knife 0.85"
    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS)
    cv2.rectangle(img, (w//4, h//4 - text_h - 10), (w//4 + text_w, h//4), WEAPON_COLOR, -1)
    cv2.putText(img, label, (w//4, h//4 - 5),
               cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, TEXT_COLOR, FONT_THICKNESS)
    
    return img, [1]  # Return image and dummy detection count

def process_video(video_path, confidence=0.5):
    """Process video frames for weapon detection"""
    global stop_processing
    stop_processing = False
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("❌ Error: Could not open video source")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Create temporary video file for output
    temp_output = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
    temp_output.close()
    
    # Use MP4V codec which works better for web
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_output.name, fourcc, fps, (width, height))
    
    frame_count = 0
    total_detection_time = 0
    weapon_detections = []
    sample_frames = []  # Store sample frames for display
    
    print("🎥 Processing video...")
    
    while cap.isOpened() and not stop_processing:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Process every 2nd frame for better performance
        if frame_count % 2 == 0:
            # Run detection
            start_time = time.time()
            
            if model is not None:
                results = model.predict(
                    frame,
                    conf=confidence,
                    imgsz=640,
                    augment=False,
                    verbose=False
                )
                annotated_frame = optimized_draw_boxes(frame, results[0].boxes)
                weapons_in_frame = len(results[0].boxes)
            else:
                # Use demo detection if model is not available
                annotated_frame, _ = demo_detection(frame, confidence)
                weapons_in_frame = 1
                
            detection_time = time.time() - start_time
            total_detection_time += detection_time
            
            # Count weapons in this frame
            weapon_detections.append(weapons_in_frame)
            
            # Write frame to output video
            out.write(annotated_frame)
            
            # Store sample frames for display
            if frame_count % 30 == 0 and len(sample_frames) < 6:
                # Convert BGR to RGB for matplotlib
                sample_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                sample_frames.append((frame_count, sample_frame))
            
            # Display progress
            if frame_count % 30 == 0:
                print(f"Processed {frame_count} frames - {weapons_in_frame} weapons detected")
        
        frame_count += 1
    
    # Cleanup
    cap.release()
    out.release()
    
    # Calculate statistics
    avg_detection_time = total_detection_time / (frame_count / 2) if frame_count > 0 else 0
    max_weapons = max(weapon_detections) if weapon_detections else 0
    avg_weapons = sum(weapon_detections) / len(weapon_detections) if weapon_detections else 0
    
    stats = {
        "total_frames": frame_count,
        "max_weapons": max_weapons,
        "avg_weapons": round(avg_weapons, 2),
        "avg_detection_time": round(avg_detection_time, 3)
    }
    
    print("\n📊 Processing Complete!")
    print(f"- Total frames processed: {frame_count}")
    print(f"- Maximum weapons in a frame: {max_weapons}")
    print(f"- Average weapons per frame: {avg_weapons:.2f}")
    print(f"- Average detection time: {avg_detection_time:.3f}s per frame")
    
    return temp_output.name, sample_frames, stats

def display_sample_frames(sample_frames):
    """Display sample frames from the processed video"""
    if not sample_frames:
        return None
        
    n_frames = len(sample_frames)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flat
    
    for i, (frame_num, frame) in enumerate(sample_frames):
        if i < len(axes):
            axes[i].imshow(frame)
            axes[i].set_title(f"Frame {frame_num}")
            axes[i].axis('off')
    
    # Hide any unused subplots
    for i in range(n_frames, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    # Save the plot to a temporary file
    temp_img = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
    plt.savefig(temp_img.name)
    plt.close()
    
    return temp_img.name

def process_video_wrapper(video_file, confidence=0.5):
    """Wrapper function for Gradio interface"""
    try:
        if video_file is None:
            return None, None, "Please upload a video file"
        
        # Handle both file paths (strings) and file objects
        if isinstance(video_file, str):
            # It's already a file path
            video_path = video_file
        else:
            # It's a file object, get the path
            video_path = video_file
        
        # Process the video
        output_video_path, sample_frames, stats = process_video(video_path, confidence)
        
        # Display sample frames
        sample_frames_img = display_sample_frames(sample_frames)
        
        # Return results
        return output_video_path, sample_frames_img, str(stats)
    
    except Exception as e:
        import traceback
        error_msg = f"Error: {str(e)}\n\nTraceback:\n{traceback.format_exc()}"
        return None, None, error_msg

def stop_processing_fn():
    """Stop the video processing"""
    global stop_processing
    stop_processing = True
    return "⏹️ Stopping processing..."

# Create Gradio interface
with gr.Blocks(title="Weapon Detection System", css=".gradio-container {background-color: #f0f0f0}") as demo:
    gr.Markdown("""
    # 🔫 Real-Time Weapon Detection System
    Detect weapons in videos (highlighted in red)
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Upload & Settings")
            video_input = gr.Video(label="Upload Video", sources=["upload"])
            confidence_slider = gr.Slider(
                minimum=0.1, 
                maximum=0.9, 
                value=0.5, 
                step=0.05, 
                label="Confidence Threshold",
                info="Higher values reduce false positives but may miss some weapons"
            )
            with gr.Row():
                process_btn = gr.Button("Start Detection", variant="primary")
                stop_btn = gr.Button("Stop Detection", variant="stop")
            
            gr.Markdown("""
            ### Instructions:
            1. Upload a video file
            2. Adjust confidence threshold if needed
            3. Click 'Start Detection'
            4. View results in the right panel
            5. Use 'Stop Detection' to cancel processing
            """)
        
        with gr.Column(scale=2):
            gr.Markdown("### Results")
            with gr.Tab("Processed Video"):
                video_output = gr.Video(label="Processed Video")
            with gr.Tab("Sample Frames"):
                sample_output = gr.Image(label="Sample Detection Frames")
            with gr.Tab("Statistics"):
                stats_output = gr.Textbox(label="Processing Statistics", lines=6)
    
    process_btn.click(
        fn=process_video_wrapper,
        inputs=[video_input, confidence_slider],
        outputs=[video_output, sample_output, stats_output]
    )
    
    stop_btn.click(
        fn=stop_processing_fn,
        outputs=stats_output
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)