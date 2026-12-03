# Day 13 - Image Transformations & Image Enhancement

## Part 1: Each Transformation I Implemented

### 1. Translation
Translation moves the image horizontally and vertically.
We use a 2x3 matrix to shift the image left, right, up or down.
It is used to align images and to correct the position of a document.

### 2. Rotation
Rotation rotates the image by a given angle around its center.
We used `cv2.getRotationMatrix2D` to rotate the image by 45, 90 degrees.
It is used to straighten tilted photos and documents.

### 3. Scaling
Scaling changes the size of the image.
We can make the image bigger or smaller using `fx` and `fy`.
It is used to resize images for models, to zoom in, or to reduce file size.

### 4. Affine Transformation
Affine Transformation uses 3 points to transform the image.
It can rotate, scale, translate and shear the image at the same time.
It keeps straight lines straight, but changes angles and lengths.
It is used for image alignment and face alignment.

### 5. Perspective Transformation
Perspective Transformation uses 4 points to correct the view of an image.
It converts a tilted or angled view into a top-down straight view.
It is used to straighten a tilted document photo taken from mobile.

---

## Part 2: Purpose of Each Enhancement Technique

### 1. Brightness Adjustment
Brightness controls the lightness or darkness of the image.
Increasing brightness makes a dark document readable.
Decreasing brightness reduces over-exposure in bright documents.

### 2. Contrast Adjustment
Contrast controls the difference between dark and light areas.
Increasing contrast makes black text darker and white background whiter.
It makes the text sharp and easy to read.

### 3. Gaussian Blur
Gaussian Blur removes small noise and smooths the image.
It uses a Gaussian kernel to blur the image slightly.
It is used to clean the image before edge detection.

### 4. Median Blur
Median Blur removes salt-and-pepper noise.
It replaces each pixel with the median value of its neighbours.
It is very good for scanned documents with black-white dots.

### 5. Bilateral Filter
Bilateral Filter removes noise but keeps edges sharp.
Unlike other blurs, it does not blur the text edges.
It is the best filter for documents because text stays clear.

### 6. Image Sharpening
Sharpening makes edges and text more clear and crisp.
We used a sharpening kernel to highlight the text boundaries.
It is used as the last step to make the final document look clean.

---

## Part 3: Which Transformation Had the Biggest Impact on Document Quality?

Perspective Transformation had the biggest impact on document quality.

Most document photos are taken at an angle, so the document looks tilted
and distorted. Perspective Transformation fixes all 4 corners and
converts the tilted photo into a straight, top-down view.

After this transformation, the document looks like it was scanned.
The text becomes straight, the lines become aligned, and OCR accuracy
becomes much higher. Without this step, all other enhancements
give less benefit.

---

## Part 4: Challenges I Faced During Implementation

1.  Finding the correct 4 corners for Perspective Transformation was difficult.
    If one corner was wrong, the whole document became distorted.

2.  Bilateral Filter was slow on large images. I had to reduce image size
    and adjust its parameters to make it faster.

