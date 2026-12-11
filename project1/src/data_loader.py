import os
import cv2

def load_sample_images(folder_path="data/sample_inputs"):
    """Loads all valid images from the sample_inputs directory."""
    valid_extensions = (".jpg", ".jpeg", ".png")
    images = []

    if not os.path.exists(folder_path):
        print(f"[ERROR] Directory '{folder_path}' not found.")
        return images

    for filename in sorted(os.listdir(folder_path)):
        if filename.lower().endswith(valid_extensions):
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path)
            if img is not None:
                images.append({
                    "filename": filename,
                    "path": img_path,
                    "image": img,
                    "shape": img.shape
                })
            else:
                print(f"[WARNING] Could not read image: {filename}")

    return images
