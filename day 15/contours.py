import cv2

# Read image
image = cv2.imread("input_images/shapes.jpg")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Threshold - convert to black & white
_, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# Find contours
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Draw all contours
output = image.copy()
cv2.drawContours(output, contours, -1, (0, 255, 0), 2)

cv2.imwrite("output_images/contours.jpg", output)
print(f"Total Contours Found: {len(contours)}")