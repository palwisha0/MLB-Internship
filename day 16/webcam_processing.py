import cv2

# 0 = default webcam
cap = cv2.VideoCapture(0)

# Get webcam FPS and size
fps = int(cap.get(cv2.CAP_PROP_FPS))
if fps == 0:
    fps = 20  # fallback if webcam doesn't report FPS

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Webcam - FPS: {fps}, Size: {width}x{height}")

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("webcam_processed.mp4", fourcc, fps, (width, height))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Webcam - Original", frame)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    cv2.imshow("Webcam - Processed", edges_bgr)
    out.write(edges_bgr)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()