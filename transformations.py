import cv2
import numpy as np

img = cv2.imread("input_images/doc1.jpg")
h, w = img.shape[:2]

# 1. Translation - 100 right, 50 down
M1 = np.float32([[1,0,100],[0,1,50]])
translated = cv2.warpAffine(img, M1, (w,h))

# 2. Rotation - 45 degree
M2 = cv2.getRotationMatrix2D((w//2, h//2), 45, 1.0)
rotated = cv2.warpAffine(img, M2, (w,h))

# 3. Scaling - 1.5x
scaled = cv2.resize(img, None, fx=1.5, fy=1.5)

# 4. Affine - 3 points
pts1 = np.float32([[50,50],[200,50],[50,200]])
pts2 = np.float32([[10,100],[200,50],[100,250]])
M3 = cv2.getAffineTransform(pts1, pts2)
affine = cv2.warpAffine(img, M3, (w,h))

# 5. Perspective - 4 corners se seedha
pts1 = np.float32([[100,100],[400,80],[50,400],[400,400]])
pts2 = np.float32([[0,0],[400,0],[0,400],[400,400]])
M4 = cv2.getPerspectiveTransform(pts1, pts2)
perspective = cv2.warpPerspective(img, M4, (400,400))

cv2.imwrite("output_images/translated.jpg", translated)
cv2.imwrite("output_images/rotated.jpg", rotated)
cv2.imwrite("output_images/scaled.jpg", scaled)
cv2.imwrite("output_images/affine.jpg", affine)
cv2.imwrite("output_images/perspective.jpg", perspective)
print("All Transformations Done!")