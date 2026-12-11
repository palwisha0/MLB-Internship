import os
import json
import cv2

def save_slots(slots, json_path="data/slot_coords.json"):
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(slots, f, indent=4)
    print(f"[INFO] Saved {len(slots)} parking slots to {json_path}")

def load_slots(json_path="data/slot_coords.json"):
    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            return json.load(f)
    return []

def interactive_slot_selector(image, save_path="data/slot_coords.json"):
    """
    Opens an OpenCV window to draw parking slots by dragging the mouse.
    Controls:
      - Drag Left Mouse Button: Draw slot box
      - 'u': Undo last box
      - 's': Save & Exit
      - 'q': Quit without saving
    """
    slots = []
    drawing = False
    ix, iy = -1, -1
    temp_img = image.copy()

    def draw_rectangle(event, x, y, flags, param):
        nonlocal ix, iy, drawing, temp_img
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            ix, iy = x, y
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            temp_img = image.copy()
            for s in slots:
                cv2.rectangle(temp_img, (s[0], s[1]), (s[2], s[3]), (0, 255, 0), 2)
            cv2.rectangle(temp_img, (ix, iy), (x, y), (255, 0, 0), 2)
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            x1, y1 = min(ix, x), min(iy, y)
            x2, y2 = max(ix, x), max(iy, y)
            if (x2 - x1) > 10 and (y2 - y1) > 10:
                slots.append([x1, y1, x2, y2])
            temp_img = image.copy()
            for idx, s in enumerate(slots):
                cv2.rectangle(temp_img, (s[0], s[1]), (s[2], s[3]), (0, 255, 0), 2)
                cv2.putText(temp_img, str(idx + 1), (s[0] + 4, s[1] + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    window_name = "Mark Parking Slots (Drag Mouse | 'u'=Undo, 's'=Save, 'q'=Quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, draw_rectangle)

    while True:
        cv2.imshow(window_name, temp_img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("u") and slots:
            slots.pop()
            temp_img = image.copy()
            for idx, s in enumerate(slots):
                cv2.rectangle(temp_img, (s[0], s[1]), (s[2], s[3]), (0, 255, 0), 2)
        elif key == ord("s"):
            save_slots(slots, save_path)
            break
        elif key == ord("q"):
            break

    cv2.destroyAllWindows()
    return slots
