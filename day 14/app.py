import cv2
import numpy as np
import gradio as gr
import os

def detect_boundary(image):
    if image is None:
        return None, None, None

    img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    orig = img.copy()

    # 1. Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. Gaussian Blur
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 3. Canny Edge Detection
    edges = cv2.Canny(blur, 50, 150)

    # 4. Morphological Closing
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    # 5. Largest Contour = Document Boundary
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final = orig.copy()

    if len(contours) > 0:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(final, [largest], -1, (0, 255, 0), 4)
        x, y, w, h = cv2.boundingRect(largest)
        cv2.rectangle(final, (x, y), (x+w, y+h), (255, 0, 0), 3)

    final_rgb = cv2.cvtColor(final, cv2.COLOR_BGR2RGB)
    edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    closed_rgb = cv2.cvtColor(closed, cv2.COLOR_GRAY2RGB)

    return final_rgb, edges_rgb, closed_rgb

with gr.Blocks(title="Day 14 - Document Boundary Detection") as demo:
    gr.Markdown("# 📄 Day 14 - Document Boundary Detection Tool")
    gr.Markdown("Upload a document image to detect its boundary using Canny + Morphology.")

    with gr.Row():
        inp = gr.Image(type="numpy", label="Upload Document Image")
        out_final = gr.Image(label="Final Image with Detected Boundary")

    with gr.Row():
        out_edge = gr.Image(label="Canny Edge Detection")
        out_morph = gr.Image(label="Morphological Operation (Closing)")

    btn = gr.Button("Detect Boundary")
    btn.click(fn=detect_boundary, inputs=inp, outputs=[out_final, out_edge, out_morph])

# Cloudflare ke liye important setting
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
        show_error=True
    )