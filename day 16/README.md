# Day-16: Real-Time Video Processing Tool

## How OpenCV Reads Videos
OpenCV uses `cv2.VideoCapture()` to read videos. A video is a sequence of images called frames. OpenCV reads one frame at a time in a loop using `cap.read()`. It returns `ret` (True/False) and `frame`. When `ret` is False, the video is finished.

## What is FPS?
FPS means Frames Per Second. It tells how many frames are shown in 1 second.
Example: 30 FPS = 30 images per second. Higher FPS = smoother video. Lower FPS = choppy video.

## Processing Techniques Applied
1.  **Grayscale Conversion:** Converted BGR frame to Gray using `cv2.cvtColor()` to reduce data and make processing faster.
2.  **Gaussian Blur:** Applied `cv2.GaussianBlur()` with (5,5) kernel to remove noise and smooth the image.
3.  **Canny Edge Detection:** Applied `cv2.Canny()` with thresholds 50 and 150 to find edges / outlines of objects.



