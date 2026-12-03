import cv2
import numpy as np
import gradio as gr
import os
from datetime import datetime

OUTPUT_DIR = "output_images"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def process_image(image, operation, resize_w, resize_h, rotate_angle,
                  flip_code, brightness, contrast, shape_type,
                  text_input, crop_x, crop_y, crop_w, crop_h):
    try:
        if image is None:
            return None, None, "⚠️ Please upload an image before proceeding."

        # Gradio RGB deta hai, OpenCV BGR me kaam karta hai
        img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        h, w = img_bgr.shape[:2]
        result_bgr = img_bgr.copy()
        msg = ""

        if operation == "Original (BGR vs RGB Compare)":
            result_bgr = img_bgr.copy()
            msg = "✅ BGR vs RGB: OpenCV BGR me parhta hai, Gradio RGB me dikhata hai. Hum ne sahi convert kiya is liye color sahi lag rahe hain."

        elif operation == "Convert to Grayscale":
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            result_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            msg = "✅ Grayscale me convert ho gaya."

        elif operation == "Resize":
            if resize_w is None or resize_h is None or resize_w <= 0 or resize_h <= 0:
                return None, None, "⚠️ Please enter valid width and height for resize."
            result_bgr = cv2.resize(img_bgr, (int(resize_w), int(resize_h)))
            msg = f"✅ Resize ho gaya: {int(resize_w)}x{int(resize_h)}"

        elif operation == "Rotate":
            if rotate_angle == 90:
                result_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
            elif rotate_angle == 180:
                result_bgr = cv2.rotate(img_bgr, cv2.ROTATE_180)
            elif rotate_angle == 270:
                result_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
            msg = f"✅ {rotate_angle}° Rotate ho gaya."

        elif operation == "Flip":
            code = 1 if flip_code == "Horizontal" else 0 if flip_code == "Vertical" else -1
            result_bgr = cv2.flip(img_bgr, code)
            msg = f"✅ {flip_code} Flip ho gaya."

        elif operation == "Crop":
            if crop_x is None or crop_y is None or crop_w is None or crop_h is None:
                return None, None, "⚠️ Please enter all crop values."
            x, y, cw, ch = int(crop_x), int(crop_y), int(crop_w), int(crop_h)
            if x < 0 or y < 0 or x+cw > w or y+ch > h or cw <= 0 or ch <= 0:
                return None, None, f"⚠️ Invalid crop. Image size {w}x{h} hai. x+w <= {w} aur y+h <= {h} rakhen."
            result_bgr = img_bgr[y:y+ch, x:x+cw]
            msg = f"✅ Crop ho gaya: x={x}, y={y}, w={cw}, h={ch}"

        elif operation == "Draw Shapes":
            if shape_type == "Rectangle":
                cv2.rectangle(result_bgr, (50, 50), (w-50, h-50), (0, 255, 0), 3)
            elif shape_type == "Circle":
                cv2.circle(result_bgr, (w//2, h//2), min(w, h)//4, (255, 0, 0), 3)
            elif shape_type == "Line":
                cv2.line(result_bgr, (0, 0), (w, h), (0, 0, 255), 3)
            elif shape_type == "Polygon":
                pts = np.array([[w//2, 50], [w-50, h-50], [50, h-50]], np.int32)
                cv2.polylines(result_bgr, [pts], True, (255, 255, 0), 3)
            msg = f"✅ {shape_type} draw ho gaya."

        elif operation == "Add Text":
            if not text_input or not text_input.strip():
                return None, None, "⚠️ Please enter text to add."
            today = datetime.now().strftime("%Y-%m-%d")
            full_text = f"{text_input} | {today}"
            cv2.putText(result_bgr, full_text, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            msg = "✅ Text add ho gaya."

        elif operation == "Brightness & Contrast":
            alpha = float(contrast) / 100.0
            beta = int(brightness)
            result_bgr = cv2.convertScaleAbs(img_bgr, alpha=alpha, beta=beta)
            msg = f"✅ Brightness {beta}, Contrast {alpha:.2f} apply ho gaya."

        # Wapis BGR -> RGB for Gradio
        original_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        result_rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)

        # Save
        filename = f"{OUTPUT_DIR}/processed_{operation.replace(' ','_').lower()}_{datetime.now().strftime('%H%M%S')}.jpg"
        cv2.imwrite(filename, result_bgr)

        # Side by Side
        side_by_side = np.hstack([
            cv2.resize(original_rgb, (result_rgb.shape[1], result_rgb.shape[0])),
            result_rgb
        ])

        return result_rgb, side_by_side, msg + f" | Saved as {filename}"

    except Exception as e:
        return None, None, f"❌ Error: {str(e)}. Please try with another valid image."

def get_info(image):
    if image is None:
        return "Please upload an image first."
    try:
        h, w, c = image.shape
        return f"Dimensions: {w} x {h} | Channels: {c} | Shape: {image.shape}"
    except Exception as e:
        return f"Invalid file. Please upload a valid image. Error: {e}"

with gr.Blocks(title="Image Processing Toolkit - Day 12") as demo:
    gr.Markdown("# 🖼️ Image Processing Toolkit - Day 12 | OpenCV + Gradio")
    gr.Markdown("Upload an image, select operation, and click Process.")

    with gr.Row():
        inp = gr.Image(label="Upload Image", type="numpy")
        out = gr.Image(label="Processed Image")
    with gr.Row():
        side = gr.Image(label="Original vs Processed (Side by Side)")

    info = gr.Textbox(label="Image Info", interactive=False)
    status = gr.Textbox(label="Status", interactive=False)

    operation = gr.Dropdown(
        ["Original (BGR vs RGB Compare)", "Convert to Grayscale", "Resize", "Rotate",
         "Flip", "Crop", "Draw Shapes", "Add Text", "Brightness & Contrast"],
        value="Convert to Grayscale", label="Select Operation"
    )
    with gr.Row():
        resize_w = gr.Number(value=400, label="Resize Width")
        resize_h = gr.Number(value=300, label="Resize Height")
        rotate_angle = gr.Dropdown([90, 180, 270], value=90, label="Rotate Angle")
        flip_code = gr.Dropdown(["Horizontal", "Vertical", "Both"], value="Horizontal", label="Flip Type")
    with gr.Row():
        shape_type = gr.Dropdown(["Rectangle", "Circle", "Line", "Polygon"], value="Rectangle", label="Shape")
        text_input = gr.Textbox(value="Your Name", label="Custom Text (Your Name)")
    with gr.Row():
        crop_x = gr.Number(value=50, label="Crop X")
        crop_y = gr.Number(value=50, label="Crop Y")
        crop_w = gr.Number(value=200, label="Crop Width")
        crop_h = gr.Number(value=200, label="Crop Height")
    with gr.Row():
        brightness = gr.Slider(-50, 50, value=0, label="Brightness")
        contrast = gr.Slider(50, 150, value=100, label="Contrast %")

    btn_info = gr.Button("Show Image Info")
    btn = gr.Button("Process Image", variant="primary")

    btn_info.click(get_info, inputs=inp, outputs=info)
    btn.click(process_image,
              inputs=[inp, operation, resize_w, resize_h, rotate_angle, flip_code,
                      brightness, contrast, shape_type, text_input, crop_x, crop_y, crop_w, crop_h],
              outputs=[out, side, status])

if __name__ == "__main__":
    # Cloudflare ke liye - share=True nahi chahiye, sirf local port
    demo.launch(server_name="0.0.0.0", server_port=7860,)

