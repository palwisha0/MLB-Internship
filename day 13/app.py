import gradio as gr
import os
from PIL import Image, ImageEnhance
from datetime import datetime

# output_images فولڈر بناؤ، اگر نہیں ہے تو
os.makedirs("output_images", exist_ok=True)

def process_image(input_img, transformation, enhancement, brightness, contrast):
    if input_img is None:
        return None

    # PIL Image بناؤ
    img = input_img.copy()

    # 1. Transformation
    if transformation == "Auto Rotate":
        img = img.rotate(90, expand=True)
    elif transformation == "Grayscale":
        img = img.convert("L").convert("RGB")
    elif transformation == "Flip":
        img = img.transpose(Image.FLIP_LEFT_RIGHT)

    # 2. Enhancement
    if enhancement == "Brightness":
        img = ImageEnhance.Brightness(img).enhance(brightness)
    elif enhancement == "Contrast":
        img = ImageEnhance.Contrast(img).enhance(contrast)
    elif enhancement == "Sharpness":
        img = ImageEnhance.Sharpness(img).enhance(1.5)

    # 3. سب سے ضروری کام - output_images میں Save کرو
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = f"output_images/final_result_{timestamp}.jpg"
    img.save(save_path)
    print(f"Saved to: {save_path}")

    return img

# Gradio Interface
with gr.Blocks(title="Image Processing App") as demo:
    gr.Markdown("# 🖼️ Image Processing App - Day 13")

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="Upload Image")
            transformation = gr.Dropdown(
                ["None", "Auto Rotate", "Grayscale", "Flip"],
                value="None",
                label="1. Transformation"
            )
            enhancement = gr.Dropdown(
                ["None", "Brightness", "Contrast", "Sharpness"],
                value="None",
                label="2. Enhancement"
            )
            brightness = gr.Slider(0.5, 2.0, value=1.0, label="Brightness")
            contrast = gr.Slider(0.5, 2.0, value=1.0, label="Contrast")
            btn = gr.Button("Apply All", variant="primary")

        with gr.Column():
            output_image = gr.Image(type="pil", label="Final Result")

    btn.click(
        fn=process_image,
        inputs=[input_image, transformation, enhancement, brightness, contrast],
        outputs=output_image
    )

demo.launch(server_name="127.0.0.1", server_port=7860, share=True)