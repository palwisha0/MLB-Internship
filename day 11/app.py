import gradio as gr
from ultralytics import YOLO
from PIL import Image
import numpy as np

# load Model
model = YOLO("yolov8n.pt")

def detect_objects(image):
    
    results = model(image, conf=0.5)
    annotated_img = results[0].plot()
    annotated_img = annotated_img[:, :, ::-1]
    return Image.fromarray(annotated_img)

# Gradio Interface
demo = gr.Interface(
    fn=detect_objects,
    inputs=gr.Image(type="pil", label="Apni Image Upload Karo"),
    outputs=gr.Image(type="pil", label="Detected Objects"),
    title="Day-11: Object Detection using YOLOv8",
    description="Koi bhi image upload karo, YOLO us me objects ko dhoondh kar Bounding Box bana dega."
)

if __name__ == "__main__":
    demo.launch()