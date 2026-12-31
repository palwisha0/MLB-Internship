import os
import time
import cv2
import numpy as np
import gradio as gr

os.makedirs("outputs", exist_ok=True)

def segment_image(img, binary_thresh, block_size, c_val, best_method, invert_mask):
    if img is None:
        return None, None, None, None, "Please upload an image first."

    # Ensure block_size is odd and >= 3
    block_size = int(block_size)
    if block_size % 2 == 0:
        block_size += 1

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    thresh_type = cv2.THRESH_BINARY_INV if invert_mask else cv2.THRESH_BINARY

    # 1. Binary Thresholding
    _, binary_mask = cv2.threshold(blurred, int(binary_thresh), 255, thresh_type)

    # 2. Adaptive Thresholding
    adaptive_mask = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresh_type, block_size, int(c_val)
    )

    # 3. Otsu Thresholding
    otsu_val, otsu_mask = cv2.threshold(blurred, 0, 255, thresh_type + cv2.THRESH_OTSU)

    # Select best mask for Foreground Extraction
    if best_method == "Binary":
        chosen_mask = binary_mask
    elif best_method == "Adaptive":
        chosen_mask = adaptive_mask
    else:
        chosen_mask = otsu_mask

    # Foreground Extraction (white background replacement for clean look)
    fg_only = cv2.bitwise_and(img, img, mask=chosen_mask)
    white_bg = np.ones_like(img) * 255
    inv_chosen = cv2.bitwise_not(chosen_mask)
    bg_part = cv2.bitwise_and(white_bg, white_bg, mask=inv_chosen)
    segmented_result = cv2.add(fg_only, bg_part)

    # Save best result automatically
    filename = f"outputs/segmented_{best_method.lower()}_{int(time.time())}.jpg"
    cv2.imwrite(filename, cv2.cvtColor(segmented_result, cv2.COLOR_RGB2BGR))

    status = (
        f"### Segmentation Complete\n"
        f"- **Otsu Auto-Threshold:** `{otsu_val:.1f}`\n"
        f"- **Selected Foreground Method:** `{best_method}`\n"
        f"- **Saved Best Result:** `{filename}`"
    )

    return binary_mask, adaptive_mask, otsu_mask, segmented_result, status

with gr.Blocks(title="Document & Object Segmentation Tool") as demo:
    gr.Markdown("# ✂️ Document & Object Segmentation Tool")
    gr.Markdown("Upload a document or object image to compare **Binary**, **Adaptive**, and **Otsu Thresholding**, and extract the foreground.")

    with gr.Row():
        with gr.Column(scale=1):
            input_img = gr.Image(label="Input Image", type="numpy")
            invert_chk = gr.Checkbox(value=True, label="Invert Mask (Check for dark text/object on light background)")
            best_choice = gr.Radio(["Adaptive", "Otsu", "Binary"], value="Adaptive", label="Method for Foreground Extraction & Saving")
            binary_slider = gr.Slider(0, 255, value=127, step=1, label="Binary Threshold Value")
            block_slider = gr.Slider(3, 51, value=21, step=2, label="Adaptive Block Size (Odd)")
            c_slider = gr.Slider(-10, 30, value=8, step=1, label="Adaptive Constant (C)")
            run_btn = gr.Button("Segment & Save Best Result", variant="primary")

        with gr.Column(scale=2):
            with gr.Row():
                out_binary = gr.Image(label="1. Binary Thresholding")
                out_adaptive = gr.Image(label="2. Adaptive Thresholding")
            with gr.Row():
                out_otsu = gr.Image(label="3. Otsu Thresholding")
                out_fg = gr.Image(label="4. Segmented Foreground (Saved)")
            status_md = gr.Markdown()

    run_btn.click(
        fn=segment_image,
        inputs=[input_img, binary_slider, block_slider, c_slider, best_choice, invert_chk],
        outputs=[out_binary, out_adaptive, out_otsu, out_fg, status_md]
    )

if __name__ == "__main__":
    demo.launch()
