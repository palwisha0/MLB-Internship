import cv2
import numpy as np
import time

# Load two images of the same object/scene from different angles
img1 = cv2.imread("dataset/pair1_a.jpg")
img2 = cv2.imread("dataset/pair1_b.jpg")


gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

# --- 1. Harris Corner Detection ---
start_harris = time.time()
gray_float = np.float32(gray1)
dst = cv2.cornerHarris(gray_float, blockSize=2, ksize=3, k=0.04)
dst = cv2.dilate(dst, None)

harris_img = img1.copy()
harris_img[dst > 0.01 * dst.max()] = [0, 0, 255]  # Mark corners in red
harris_time = time.time() - start_harris
print(f"Harris Corner Detection Time: {harris_time:.4f}s")

cv2.imwrite("output_harris.jpg", harris_img)

# --- 2. ORB Keypoint Detection ---
start_orb = time.time()
orb = cv2.ORB_create(nfeatures=500)
kp1, des1 = orb.detectAndCompute(gray1, None)
kp2, des2 = orb.detectAndCompute(gray2, None)
orb_time = time.time() - start_orb
print(f"ORB Detection Time (Image 1): {orb_time:.4f}s | Keypoints found: {len(kp1)}")

orb_kp_img = cv2.drawKeypoints(img1, kp1, None, color=(0, 255, 0), flags=0)
cv2.imwrite("output_orb_keypoints.jpg", orb_kp_img)

# --- 3. Feature Matching (ORB + Brute Force Matcher) ---
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
matches = bf.match(des1, des2)
matches = sorted(matches, key=lambda x: x.distance)  # Sort by best match

matched_img = cv2.drawMatches(
    img1, kp1, img2, kp2, matches[:40], None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)
cv2.imwrite("output_bf_matches.jpg", matched_img)
print(f"Total Brute-Force Matches: {len(matches)}")
