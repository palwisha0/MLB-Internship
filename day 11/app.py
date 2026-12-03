import gradio as gr
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

def detect(image):
    results = model(image)
    return results[0].plot()

demo = gr.Interface(
    fn=detect,
    inputs=gr.Image(type="pil", label="Apni Image Upload Karo"),
    outputs=gr.Image(label="Detected Image"),
    title="Object Detection using YOLOv8",
    description="YOLOv8 se Object Detection - Day 11 Project"
)

# Share=False - Kyunke hum Cloudflare se link banayenge
demo.launch(share=False)