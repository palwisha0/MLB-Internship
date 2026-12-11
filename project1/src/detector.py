from ultralytics import YOLO

class VehicleDetector:
    def __init__(self, model_path="yolov8n.pt", conf_threshold=0.30):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        # COCO vehicle classes: 2=car, 3=motorcycle, 5=bus, 7=truck
        self.vehicle_classes = [2, 3, 5, 7]

    def detect(self, image):
        results = self.model(image, conf=self.conf_threshold, verbose=False)[0]
        vehicles = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id in self.vehicle_classes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                vehicles.append({
                    "bbox": [x1, y1, x2, y2],
                    "conf": round(conf, 2),
                    "class_id": cls_id
                })

        return vehicles
