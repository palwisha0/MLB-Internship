import os
import cv2
from skimage import data

os.makedirs("dataset", exist_ok=True)

# Purani files saaf karein
for old_file in os.listdir("dataset"):
    os.remove(os.path.join("dataset", old_file))

# 10 Real-World Built-in Images (Objects, Products, Text/Page, Structures, etc.)
real_samples = [
    ("pair1_camera_object", data.camera()),
    ("pair2_coffee_product", data.coffee()),
    ("pair3_book_page", data.page()),
    ("pair4_clock_object", data.clock()),
    ("pair5_coins_product", data.coins()),
    ("pair6_rocket_landmark", data.rocket()),
    ("pair7_astronaut", data.astronaut()),
    ("pair8_brick_building", data.brick()),
    ("pair9_chelsea_cat", data.chelsea()),
    ("pair10_horse", data.horse()),
]

def create_second_view(img):
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    # Doosra angle: 18 degree rotation + thora zoom + lighting change
    M = cv2.getRotationMatrix2D(center, angle=18, scale=0.88)
    view_b = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    view_b = cv2.convertScaleAbs(view_b, alpha=1.08, beta=10)
    return view_b

for name, img in real_samples:
    # Agar image grayscale hai to BGR mein convert karein, warna RGB se BGR
    if len(img.shape) == 2:
        img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    img_b = create_second_view(img_bgr)

    cv2.imwrite(f"dataset/{name}_a.jpg", img_bgr)
    cv2.imwrite(f"dataset/{name}_b.jpg", img_b)
    print(f"✅ {name}_a.jpg aur {name}_b.jpg ban gayein!")

print("\n🎉 Mukammal! Ab aap ke 'dataset' folder mein 10 real image pairs (20 tasveerein) aa chuki hain.")
