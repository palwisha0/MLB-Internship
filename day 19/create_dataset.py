import os
import cv2
import numpy as np
from skimage import data

os.makedirs("dataset", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# 1. Base real images from scikit-image
base_samples = [
    ("01_document_page", data.page()),
    ("02_text_document", data.text()),
    ("03_coins_plain", data.coins()),
    ("04_camera_object", data.camera()),
    ("05_coffee_object", data.coffee()),
    ("06_clock_object", data.clock()),
    ("07_horse_silhouette", data.horse()),
    ("08_astronaut", data.astronaut()),
]

for name, img in base_samples:
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(f"dataset/{name}.jpg", bgr)

# 2. Create synthetic document & object images with uneven lighting and shadows
def make_document(shadow=False, uneven=False, label="INVOICE #101"):
    img = np.ones((450, 600, 3), dtype=np.uint8) * 245
    cv2.rectangle(img, (40, 40), (560, 410), (20, 20, 20), 3)
    cv2.putText(img, label, (70, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (10, 10, 10), 3)
    for y in range(150, 370, 45):
        cv2.line(img, (70, y), (520, y), (40, 40, 40), 2)

    if uneven:
        gradient = np.linspace(0.45, 1.05, 600).reshape(1, 600, 1)
        img = np.clip(img * gradient, 0, 255).astype(np.uint8)
    if shadow:
        pts = np.array([[0, 0], [380, 0], [200, 450], [0, 450]], np.int32)
        overlay = img.copy()
        cv2.fillPoly(overlay, [pts], (60, 60, 60))
        img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
    return img

def make_object_plain(shape="circle", shadow=False):
    img = np.ones((400, 400, 3), dtype=np.uint8) * 235
    if shadow:
        cv2.circle(img, (225, 225), 95, (130, 130, 130), -1)
    if shape == "circle":
        cv2.circle(img, (200, 200), 90, (40, 60, 180), -1)
    else:
        cv2.rectangle(img, (110, 110), (290, 290), (30, 130, 50), -1)
    return img

extra_images = {
    "09_doc_clean.jpg": make_document(False, False, "CLEAN DOCUMENT"),
    "10_doc_shadow.jpg": make_document(True, False, "SHADOW DOCUMENT"),
    "11_doc_uneven_light.jpg": make_document(False, True, "UNEVEN LIGHTING"),
    "12_doc_shadow_uneven.jpg": make_document(True, True, "HEAVY SHADOW"),
    "13_object_plain_circle.jpg": make_object_plain("circle", False),
    "14_object_shadow_circle.jpg": make_object_plain("circle", True),
    "15_object_shadow_square.jpg": make_object_plain("square", True),
}

for fname, image in extra_images.items():
    cv2.imwrite(f"dataset/{fname}", image)

print("✅ 15 images created in 'dataset/' folder!")
