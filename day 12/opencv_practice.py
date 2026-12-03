import cv2
import os

# Folder Paths - Files are in Day-12 Main Folder
INPUT_FOLDER = "sample input images"
OUTPUT_FOLDER = "Processed Output Images"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def process_one_image(filename):
    path = os.path.join(INPUT_FOLDER, filename)
    img = cv2.imread(path)

    if img is None:
        print(f"Not Found: {filename}")
        return

    name = filename.split('.')[0]
    h, w = img.shape[:2]
    print(f"{filename} -> Size: {w}x{h}, Channels: {img.shape[2]}")

    # 1. Convert to Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(f"{OUTPUT_FOLDER}/{name}_gray.jpg", gray)

    # 2. Resize Image to 400x300
    resized = cv2.resize(img, (400, 300))
    cv2.imwrite(f"{OUTPUT_FOLDER}/{name}_resized.jpg", resized)

    # 3. Crop Center Part
    cropped = img[50:300, 50:300]
    cv2.imwrite(f"{OUTPUT_FOLDER}/{name}_cropped.jpg", cropped)

    # 4. Rotate Image - 90, 180, 270 Degrees
    cv2.imwrite(f"{OUTPUT_FOLDER}/{name}_rot90.jpg", cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE))
    cv2.imwrite(f"{OUTPUT_FOLDER}/{name}_rot180.jpg", cv2.rotate(img, cv2.ROTATE_180))
    cv2.imwrite(f"{OUTPUT_FOLDER}/{name}_rot270.jpg", cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE))

    # 5. Flip Image - Horizontal and Vertical
    cv2.imwrite(f"{OUTPUT_FOLDER}/{name}_flip_h.jpg", cv2.flip(img, 1))
    cv2.imwrite(f"{OUTPUT_FOLDER}/{name}_flip_v.jpg", cv2.flip(img, 0))

    # 6. Draw Shapes and Add Text
    out = img.copy()
    cv2.rectangle(out, (50, 50), (300, 200), (0, 255, 0), 3)
    cv2.circle(out, (200, 200), 50, (255, 0, 0), 3)
    cv2.line(out, (0, 0), (400, 400), (0, 0, 255), 3)
    cv2.putText(out, "Palwisha - 2026-12-02", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imwrite(f"{OUTPUT_FOLDER}/{name}_drawn.jpg", out)
    print(f"Done: {filename}")

# List of 5 Sample Images
files = ["landscape.jpg", "person.jpg", "vehicle.jpg", "document.jpg", "object.jpg"]

for f in files:
    process_one_image(f)

print("All 5 Images Processed! Check Processed Output Images Folder.")