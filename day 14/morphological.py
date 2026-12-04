import cv2
import numpy as np
import os

def apply_morphology(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    erosion = cv2.erode(edges, kernel, iterations=1)
    dilation = cv2.dilate(edges, kernel, iterations=1)
    opening = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel)
    closing = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    gradient = cv2.morphologyEx(edges, cv2.MORPH_GRADIENT, kernel)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    return {
        "erosion": erosion,
        "dilation": dilation,
        "opening": opening,
        "closing": closing,
        "gradient": gradient,
        "tophat": tophat,
        "blackhat": blackhat,
        "edges": edges
    }

if __name__ == "__main__":
    os.makedirs("output_images", exist_ok=True)
    img = cv2.imread("input_images/doc1.jpg")
    results = apply_morphology(img)
    for name, out in results.items():
        cv2.imwrite(f"output_images/morph_{name}.jpg", out)
    print("Morphology done!")