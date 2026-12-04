import cv2
import numpy as np
import os

def load_image(path):
    img = cv2.imread(path)
    return img

def apply_sobel(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel = cv2.magnitude(sobelx, sobely)
    return cv2.convertScaleAbs(sobel)

def apply_laplacian(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return cv2.convertScaleAbs(lap)

def apply_canny(img, low=50, high=150):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, low, high)
    return edges

if __name__ == "__main__":
    os.makedirs("output_images", exist_ok=True)
    img = load_image("input_images/doc1.jpg")
    cv2.imwrite("output_images/sobel.jpg", apply_sobel(img))
    cv2.imwrite("output_images/laplacian.jpg", apply_laplacian(img))
    cv2.imwrite("output_images/canny.jpg", apply_canny(img))
    print("Edge detection done!")