import cv2
import numpy as np

img = cv2.imread("input_images/doc1.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 1. Brightness + Contrast
bright = cv2.convertScaleAbs(gray, alpha=1.2, beta=20)

# 2. Gaussian Blur
gauss = cv2.GaussianBlur(gray, (5,5), 0)

# 3. Median Blur
median = cv2.medianBlur(gray, 5)

# 4. Bilateral Filter - Document ke liye best
bilateral = cv2.bilateralFilter(gray, 9, 75, 75)

# 5. Sharpening
kernel = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]])
sharp = cv2.filter2D(bilateral, -1, kernel)

cv2.imwrite("output_images/bright.jpg", bright)
cv2.imwrite("output_images/gauss.jpg", gauss)
cv2.imwrite("output_images/median.jpg", median)
cv2.imwrite("output_images/bilateral.jpg", bilateral)
cv2.imwrite("output_images/sharp.jpg", sharp)
print("All Enhancements Done!")