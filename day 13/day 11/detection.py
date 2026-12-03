from ultralytics import YOLO
import cv2
import os

model = YOLO("yolov8n.pt")

input_folder = "input_images"
output_folder = "output_images"
os.makedirs(output_folder, exist_ok=True)

for img_name in os.listdir(input_folder):
    if img_name.endswith((".jpg", ".png", ".jpeg")):
        img_path = os.path.join(input_folder, img_name)
        print(f"Processing: {img_name}")

        # Inference 
        results = model(img_path, conf=0.5)

        for r in results:
            im_array = r.plot()  # Bounding boxes wali image
            save_path = os.path.join(output_folder, f"detected_{img_name}")
            cv2.imwrite(save_path, im_array)
            print(f"Saved: {save_path}")

            for box in r.boxes:
                label = model.names[int(box.cls[0])]
                conf = float(box.conf[0])
                print(f"  -> {label}: {conf*100:.1f}%")

print("Sab images ho gayi!")