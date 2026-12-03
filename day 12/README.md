# 1. DIFFERENCE BETWEEN BGR AND RGB
# RGB - Red, Green, Blue
 - Used by Matplotlib, Gradio, Pillow, and web browsers.
 - Channel 0 = Red, Channel 1 = Green, Channel 2 = Blue.
 - This is the standard order used for displaying images.

# BGR - Blue, Green, Red
 - Used by OpenCV by default.
 - Channel 0 = Blue, Channel 1 = Green, Channel 2 = Red.
 - When OpenCV reads an image with cv2.imread(), it stores it in BGR order.

# Why does it matter?
 If we read an image with OpenCV (BGR) and directly display it in Gradio
 (which expects RGB) without converting, colors will look swapped.
 Red will become Blue, and Blue will become Red.
 Example: A red car will look blue.

# Solution used in this project:
 Gradio gives RGB, OpenCV needs BGR -> cv2.COLOR_RGB2BGR
 After processing, convert back BGR -> RGB for display -> cv2.COLOR_BGR2RGB

# What is a Grayscale Image?
 - A grayscale image has only 1 channel instead of 3.
 - Each pixel has a single value from 0 to 255.
 - 0 = Pure Black, 255 = Pure White, in between = shades of Gray.
 - Color image shape = (Height, Width, 3)
 - Grayscale image shape = (Height, Width)
 - Convert using: gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Why are Grayscale Images Used?
 1. Less Computation: 1 channel instead of 3, so 3x faster to process.
    Useful for real-time applications.
 2. Simpler Processing: Many algorithms like edge detection, face detection,
    and thresholding work better on grayscale because color is not needed.
 3. Removes Color Distraction: For OCR, detecting shapes, or finding edges,
    color does not add useful information. Removing color makes details clearer.
 4. Smaller File Size: Grayscale takes less storage and memory because
    it stores less data per pixel.

# 3. WHICH OPENCV FUNCTIONS I USED
 cv2.imread() - Reads an image from a file into a NumPy array.
 cv2.imwrite() - Saves a processed image to a file.
 cv2.cvtColor() - Converts BGR to Grayscale / BGR to RGB.
 cv2.resize() - Changes size of image to new width and height.
 cv2.rotate() - Rotates image by 90, 180, or 270 degrees.
 cv2.flip() - Flips image horizontally (1), vertically (0), or both (-1).
 cv2.rectangle() - Draws a rectangle on the image.
 cv2.circle() - Draws a circle on the image.
 cv2.line() - Draws a straight line on the image.
 cv2.polylines() - Draws a polygon by joining multiple points.
 cv2.putText() - Writes text on the image with font, size, color, position.
 cv2.convertScaleAbs() - Adjusts brightness (beta) and contrast (alpha).
 numpy.hstack() - To create side-by-side view of Original vs Processed.
 datetime.now() - To add current date in text and unique file names.

# 4. CHALLENGES I FACED AND HOW I SOLVED THEM
 Challenge 1: BGR Color Swap - Red Looked Blue
 Problem: When I first displayed OpenCV image in Gradio, colors were wrong.
 Solution: I learned OpenCV uses BGR and Gradio uses RGB. I added conversion
 COLOR_RGB2BGR before processing and COLOR_BGR2RGB before displaying.

 Challenge 2: App Crashed on Empty Upload
 Problem: Clicking Process without uploading image crashed the app.
 Solution: Added check -> if image is None: return warning message.
 Also wrapped whole function in try-except, so no traceback, only friendly message.

 Challenge 3: Crop Out of Bounds Error
 Problem: Entering crop values larger than image size gave error.
 Solution: Validated crop values against image size before cropping.
 If x<0 or y<0 or x+cw>w or y+ch>h -> return error message with valid range.

 Challenge 4: Invalid File / Wrong File Type
 Problem: Uploading non-image file showed confusing error.
 Solution: Used try-except in get_info() and process_image().
 If file is invalid -> return "Invalid file. Please upload a valid image."


