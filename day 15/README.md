# Day-15 - Shape Detection System

## What are Contours?
Contours are the outline / boundary lines of an object in an image.

## How Contour Detection Works
Grayscale -> Threshold -> FindContours -> approxPolyDP -> Identify Shape by corners

## Shapes Detected
- Triangle (3 corners)
- Square (4 corners, equal sides)
- Rectangle (4 corners, unequal sides)
- Circle (more than 8 corners)
- Polygon (5-8 corners)

## Challenges
- Small noise was detected as shape, solved by ignoring area < 500
- Circle vs Polygon confusion, solved by corners > 8 = Circle
- Square vs Rectangle confusion, solved by aspect ratio