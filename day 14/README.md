## 📖 Explanation

### 1. Difference between Sobel, Laplacian, and Canny

**Sobel:**
Sobel finds edges by calculating the gradient in X direction and Y direction separately. It is good for detecting vertical and horizontal edges, but the result is thick and noisy.

**Laplacian:**
Laplacian finds edges by calculating the second derivative of the image. It detects edges in all directions at once, but it is very sensitive to noise. A small noise also looks like an edge.

**Canny:**
Canny is the most advanced method. It does 4 steps: Gaussian Blur to remove noise -> Sobel to find gradient -> Non-Maximum Suppression to make edges thin -> Hysteresis Thresholding to keep only strong edges. That is why Canny gives clean, thin, and accurate edges.

**In short:** Sobel = Directional, Laplacian = Noisy but all directions, Canny = Clean + Best.

### 2. Purpose of Each Morphological Operation

**Erosion:**
Erosion shrinks white regions and removes small white noise dots. It is used to clean small unwanted spots from the edge image.

**Dilation:**
Dilation expands white regions and makes edges thicker. It is used to join broken edge lines together.

**Opening (Erosion -> Dilation):**
Opening removes small noise from outside the object, but keeps the main object size same. Used for noise removal.

**Closing (Dilation -> Erosion):**
Closing fills small black gaps and holes inside the white region. It is used to close the broken gaps in document boundary.

### 3. Which Combination Gave the Best Results?

The best combination was:

**Grayscale -> Gaussian Blur (5x5) -> Canny (50, 150) -> Morphological Closing (5x5) -> Largest Contour**

Reason:
1. Gaussian Blur removed noise before Canny.
2. Canny gave thin and clean edges.
3. Closing filled the small gaps in the boundary so the contour became closed.
4. Largest Contour selected only the document and ignored small objects in background.

Sobel and Laplacian alone gave too much noise. Without Closing, the boundary was broken in many images.

### 4. Challenges Faced While Detecting Document Boundaries

1.  **Shadows and Uneven Lighting:** Shadows were detected as edges, so the boundary went wrong.
2.  **Tilted / Rotated Documents:** When the document was tilted, the rectangle was not straight and contour detection became difficult.
3.  **Similar Background:** When the document was on a white table, the background and document looked same, so Canny could not find a clear edge.
4.  **Blurry Images:** In blurry images, edges were weak and Canny missed some parts of the boundary.
5.  **Broken Edges:** Sometimes the edge line was broken into small pieces, so we had to use Morphological Closing to join them.