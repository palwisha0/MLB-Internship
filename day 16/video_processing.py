import cv2

# 1. Read a video
input_path = "input_video.mp4"
output_path = "processed_output.mp4"

cap = cv2.VideoCapture(input_path)

# 2. Print Video Properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"FPS: {fps}")
print(f"Width: {width}, Height: {height}")
print(f"Total Frames: {total_frames}")

# 3. Setup Video Writer to save processed video
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Original Frame
    cv2.imshow("Original Video", frame)

    # 4. Convert to Grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 5. Apply Gaussian Blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 6. Apply Canny Edge Detection
    edges = cv2.Canny(blurred, 50, 150)

    # Convert edges back to BGR so VideoWriter can save it
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    cv2.imshow("Processed Video - Canny Edges", edges_bgr)

    # Save processed frame
    out.write(edges_bgr)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print("Processed video saved as:", output_path)