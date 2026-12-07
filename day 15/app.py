import cv2
import numpy as np
import gradio as gr
from PIL import Image

def detect_shapes(input_image):
    if input_image is None:
        return None, "Please upload an image first!"

    image = cv2.cvtColor(np.array(input_image), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    output = image.copy()
    results = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 500:
            continue

        perimeter = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * perimeter, True)
        corners = len(approx)
        x, y, w, h = cv2.boundingRect(approx)

        if corners == 3:
            shape = "Triangle"
        elif corners == 4:
            aspect_ratio = float(w) / h
            shape = "Square" if 0.95 <= aspect_ratio <= 1.05 else "Rectangle"
        elif corners > 8:
            shape = "Circle"
        else:
            shape = "Polygon"

        cv2.drawContours(output, [cnt], -1, (0, 255, 0), 2)
        cv2.putText(output, shape, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        results.append(f"{shape} | Area: {area:.0f} | Perimeter: {perimeter:.0f}")

    output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
    output_pil = Image.fromarray(output_rgb)

    if not results:
        return output_pil, "No shapes detected! Try another image."
    return output_pil, "\n".join(results)

demo = gr.Interface(
    fn=detect_shapes,
    inputs=gr.Image(type="pil", label="Upload Image"),
    outputs=[
        gr.Image(label="Detected Shapes"),
        gr.Textbox(label="Shape Details")
    ],
    title="Shape Detection System - Day 15",
    description="Upload an image with shapes. It will detect Circle, Square, Rectangle, Triangle and Polygon."
)

if __name__ == "__main__":
    # Cloudflare Public Link ke liye share=True lazmi hai
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True)