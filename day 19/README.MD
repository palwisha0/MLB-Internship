# Document & Object Image Segmentation Tool (Day-19)


## 1. What is Image Segmentation?
Image segmentation is a computer vision technique that partitions a digital image into multiple segments or sets of pixels. Unlike object detection—which draws a rectangular bounding box around objects—segmentation identifies the **exact pixel-by-pixel boundary** of each object.

## 2. Difference Between Binary, Adaptive, and Otsu Thresholding

| Method | How It Works | Strengths | Limitations |
| :--- | :--- | :--- | :--- |
| **Binary Thresholding** | Uses one fixed global threshold value (e.g., `127`) for every pixel in the image. | Fast and effective on clean, evenly lit images. | Fails when shadows or uneven lighting are present. |
| **Adaptive Thresholding** | Calculates a separate threshold for small local neighborhoods around each pixel. | Excels on documents, text, and images with shadows or uneven lighting. | Can introduce minor noise in plain background regions. |
| **Otsu's Thresholding** | Automatically determines the optimal global threshold value by analyzing the image's pixel intensity histogram. | No manual threshold tuning needed; works great when foreground and background intensities are clearly separated. | Still applies a single global threshold, so strong shadows can cause errors. |

## 3. Which Method Worked Best & Why?
**Adaptive Thresholding** worked best across our 15-image dataset—especially on documents with shadows and uneven lighting—because it adjusts the threshold locally rather than relying on one global value. For clean objects on plain backgrounds, **Otsu's Thresholding** also produced very clean masks automatically.

## 4. Challenges Faced During Implementation
- Handling documents with heavy shadows where global thresholding (Binary and Otsu) darkened large parts of the background.
- Tuning the `block_size` (must be an odd integer) and constant `C` in Adaptive Thresholding to balance sharp text edges against background noise.
- Configuring public tunneling for live sharing.

## Project Structure
- `create_dataset.py`: Generates 15 sample images (documents, plain objects, uneven lighting, shadows).
- `practice_segmentation.py`: Compares Binary, Adaptive, and Otsu thresholding and extracts foreground.
- `app.py`: Interactive Gradio web application for segmentation and saving results.
- `dataset/`: 15 input sample images.
- `outputs/`: Saved thresholding comparisons and segmented foreground outputs.
- `requirements.txt`: Project dependencies.
