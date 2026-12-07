import cv2

image = cv2.imread("input_images/shapes.jpg")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
_, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

for cnt in contours:
    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)

    # Ignore small noise
    if area < 500:
        continue

    print(f"Area: {area:.2f} | Perimeter: {perimeter:.2f}")

    # Bounding Rectangle
    x, y, w, h = cv2.boundingRect(cnt)
    cv2.rectangle(image, (x, y), (x+w, y+h), (255, 0, 0), 2)

    # Minimum Enclosing Circle
    (cx, cy), radius = cv2.minEnclosingCircle(cnt)
    cv2.circle(image, (int(cx), int(cy)), int(radius), (0, 0, 255), 2)

cv2.imwrite("output_images/area_perimeter.jpg", image)