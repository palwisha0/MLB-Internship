# Smart Parking Lot Occupancy Analyzer

## 1. Project Overview
The **Smart Parking Lot Occupancy Analyzer** is a hybrid Computer Vision system that analyzes overhead or angled parking lot images to automatically classify individual parking spaces as **occupied** or **vacant**. By combining classical OpenCV image processing techniques with deep learning object detection (YOLOv8), the system delivers accurate slot-level occupancy tracking and real-time summary statistics.

## 2. Dataset Used
* **Dataset:** PKLot / Roboflow Parking Lot Dataset
* **Link:** [Roboflow Parking Lot Dataset](https://roboflow.com) / [PKLot Dataset (UFPR)](https://ufpr.br)
* **Description:** Contains overhead images of parking lots captured under varying weather and lighting conditions (sunny, overcast, rainy).

## 3. Project Workflow
1. **Image Preprocessing & Enhancement (`preprocessing.py`):** Converts input images to grayscale, applies CLAHE (Contrast Limited Adaptive Histogram Equalization) to normalize shadows, and smooths noise using Gaussian Blur.
2. **Edge, Morphology & Contour Extraction (`preprocessing.py`):** Uses Canny Edge Detection and Morphological Closing to connect broken parking line segments and extract candidate rectangular contours.
3. **Slot Boundary Mapping (`slot_mapper.py`):** Supports automatic contour-based extraction as well as calibrated ROI polygons (`slot_coords.json`) for angled camera views.
4. **Vehicle Detection (`detector.py`):** Runs **YOLOv8** (`yolov8n.pt`) filtered for vehicle classes (car, motorcycle, bus, truck).
5. **Geometric Decision-Making (`analyzer.py`):** Computes **Intersection over Slot Area (IoS)** between every parking slot and detected vehicle bounding box. Slots exceeding the overlap threshold (`>= 0.30`) are marked occupied.
6. **Visualization (`visualizer.py`):** Renders semi-transparent green (vacant) and red (occupied) overlays, vehicle bounding boxes, and an occupancy statistics banner.

## 4. Technologies Used
* **Python 3.10+**
* **OpenCV (`opencv-python`):** Image enhancement, Canny edge detection, morphological transformations, contour detection, and rendering.
* **Ultralytics YOLOv8 (`ultralytics`):** Pre-trained deep learning object detector for vehicle localization.
* **NumPy (`numpy`):** Array operations and bounding-box geometry calculations.

## 5. How to Run
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place sample images in data/sample_inputs/

# 3. (Optional) Mark parking slot boundaries interactively for fixed-camera images
python main.py --select-slots

# 4. Run the full occupancy analysis pipeline
python main.py
```

## 6. Results
* Intermediate OpenCV pipeline stages (CLAHE enhanced, Canny edges, morphological closing, and detected contours) are saved in `outputs/debug_steps/`.
* Final annotated images displaying color-coded vacant/occupied slots and total occupancy percentages are saved in `outputs/final_results/`.

## 7. Challenges Faced & Future Improvements
* **Challenges Faced:**
  * *Occlusion:* Parked vehicles in angled camera views often hide painted parking lines, making pure contour detection miss occupied slots. Combining calibrated slot coordinates with YOLO solved this issue.
  * *Lighting & Shadows:* Harsh tree and building shadows created false edges during Canny detection, mitigated by applying CLAHE and Gaussian blurring.
* **Future Improvements:**
  * Add Perspective Transformation (Homography / Bird's-Eye View) to rectify heavily angled camera feeds automatically.
  * Extend support to real-time CCTV video streams (`cv2.VideoCapture`) with frame-skipping and temporal smoothing to prevent flickering predictions.
