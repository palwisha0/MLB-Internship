import cv2
import numpy as np

def preprocess_image(image):
    """Applies lighting enhancement, edge detection, and morphological operations."""
    # 1. Convert to Grayscale & apply CLAHE to normalize shadows/sunlight
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # 2. Gaussian Blur to suppress asphalt texture noise
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

    # 3. Canny Edge Detection
    edges = cv2.Canny(blurred, 50, 150)

    # 4. Morphological Closing to connect broken parking line segments
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    morph_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    return {
        "gray": gray,
        "enhanced": enhanced,
        "edges": edges,
        "morph_closed": morph_closed
    }

def detect_slot_contours(morph_closed, min_area=1500, max_area=30000):
    """Extracts candidate rectangular parking slot contours."""
    contours, _ = cv2.findContours(morph_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidate_slots = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area < area < max_area:
            # Approximate contour polygon
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)

            # Filter roughly rectangular shapes (4 to 6 vertices)
            if 4 <= len(approx) <= 6:
                x, y, w, h = cv2.boundingRect(cnt)
                aspect_ratio = float(w) / max(1, h)
                if 0.3 <= aspect_ratio <= 3.5:
                    candidate_slots.append([x, y, x + w, y + h])

    return candidate_slots
