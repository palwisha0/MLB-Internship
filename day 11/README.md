# Day 11 - Object Detection using YOLO

## What is Object Detection?

Object Detection is a Computer Vision task that identifies what objects are present in an image and where they are located. It draws a bounding box around each object and assigns a class label with a confidence score.

## How is it Different from Image Classification?

| Image Classification | Object Detection |

| Predicts one label for the whole image | Predicts multiple objects in one image |
| Example: "This is a dog" | Example: "There is a dog, a car, and a person" |
| Does not tell the location | Tells the location with bounding boxes |

In classification, we only know WHAT is in the image. In detection, we know WHAT is in the image and WHERE it is.

## What is YOLO?

YOLO stands for **You Only Look Once**.

It is a fast and popular object detection model. It looks at the whole image only once and predicts all bounding boxes and class labels at the same time. This makes it very fast and suitable for real-time applications like CCTV, self-driving cars, and traffic monitoring.

In this project, I used the pre-trained model **YOLOv8n (yolov8n.pt)** from Ultralytics. No training was done. Only inference was performed.

## Which Dataset Did I Use?

For this task, I used my own sample images for testing inference:

1.  **Street / Traffic Image (test1.jpg)** - A busy road scene
2.  **Dog Image (test2.jpg)** - A brown dog standing outdoors

These images were used to test how a pre-trained YOLO model works on different types of objects.

## What Objects Were Detected?

### 1. Street Image
Detected objects:
- **Car** - Confidence: 0.30 to 0.62
- **Person** - Confidence: 0.90
- **Truck** - Confidence: 0.71

### 2. Dog Image
Detected objects:
- **Dog** - Confidence: 0.93

All output images with bounding boxes are saved in the `runs/detect/predict/` folder.

## My Observations About the Detection Results

1.  The model was very accurate for large and clear objects. For example, the dog was detected with 93% confidence.
2.  The model was able to detect multiple objects in one image at the same time, like cars, persons, and trucks on the road.
3.  Confidence was lower for small and far objects. Cars far away on the road got low confidence (0.30 - 0.62) because they were small and unclear.
4.  Confidence was higher for close and clear objects like the truck (0.71) and the dog (0.93).
5.  YOLO works very well even without training, because it is already trained on the COCO dataset.

## How Does My Gradio App Work?

I created a simple Gradio App in `app.py`.

**Working:**
1.  User uploads an image in the Gradio interface.
2.  The app loads the pre-trained YOLOv8n model.
3.  The model runs inference on the uploaded image.
4.  The app displays the output image with bounding boxes, class labels, and confidence scores.

This makes it easy for anyone to test object detection without writing code.


