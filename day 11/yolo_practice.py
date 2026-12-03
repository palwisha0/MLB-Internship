from ultralytics import YOLO
import cv2

# 1. Load the pre-trained model
model = YOLO("yolov8n.pt")

# 2. Run detection on a single image
results = model.predict("input_images/test1.jpg", save=True, conf=0.5)

# 3. Run detection on multiple images
results = model.predict(["input_images/test1.jpg", "input_images/test2.jpg"], save=True)

# 4. Print the results
for r in results:
    print("Detected Objects:")
    for box in r.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls]
        print(f"{label} - Confidence: {conf:.2f}")

print("Done! Output is saved in runs/detect folder")