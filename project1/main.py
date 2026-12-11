import os
import sys
import cv2
from src.data_loader import load_sample_images
from src.preprocessing import preprocess_image, detect_slot_contours
from src.slot_mapper import load_slots, interactive_slot_selector
from src.detector import VehicleDetector
from src.analyzer import analyze_occupancy
from src.visualizer import save_debug_images, draw_final_annotations

def main():
    input_dir = "data/sample_inputs"
    debug_dir = "outputs/debug_steps"
    final_dir = "outputs/final_results"
    slot_json = "data/slot_coords.json"

    os.makedirs(final_dir, exist_ok=True)

    # 1. Load Sample Images
    samples = load_sample_images(input_dir)
    if not samples:
        print("[ERROR] Please add sample parking lot images to 'data/sample_inputs/' first.")
        return

    # 2. Load or Select Parking Slot Boundaries
    slots = load_slots(slot_json)
    if "--select-slots" in sys.argv:
        print("[INFO] Launching interactive slot selector on first image...")
        slots = interactive_slot_selector(samples[0]["image"], slot_json)

    # 3. Initialize YOLOv8 Vehicle Detector
    detector = VehicleDetector(model_path="yolov8n.pt", conf_threshold=0.30)

    # 4. Process Each Image Through Full Pipeline
    for item in samples:
        filename = item["filename"]
        img = item["image"]
        print(f"\n[PROCESSING] {filename}...")

        # Step A: Traditional OpenCV Preprocessing & Contour Detection
        prep_data = preprocess_image(img)
        contour_slots = detect_slot_contours(prep_data["morph_closed"])
        save_debug_images(filename, prep_data, contour_slots, img, debug_dir)

        # Use calibrated slots if available; otherwise fall back to auto-detected contours
        active_slots = slots if len(slots) > 0 else contour_slots
        print(f" - Active Parking Slots: {len(active_slots)}")

        # Step B: YOLOv8 Vehicle Detection
        vehicles = detector.detect(img)
        print(f" - Vehicles Detected: {len(vehicles)}")

        # Step C: Geometric Analysis (IoS Overlap)
        slot_results, stats = analyze_occupancy(active_slots, vehicles, ios_threshold=0.40)
        print(f" - Occupancy: {stats['occupied']}/{stats['total']} ({stats['occupancy_rate']}%) | Vacant: {stats['vacant']}")

        # Step D: Visualization & Saving Final Result
        annotated_img = draw_final_annotations(img, slot_results, vehicles, stats)
        out_path = os.path.join(final_dir, f"result_{filename}")
        cv2.imwrite(out_path, annotated_img)
        print(f" - Saved final output to: {out_path}")

if __name__ == "__main__":
    main()
