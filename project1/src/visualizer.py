import os
import cv2

def save_debug_images(filename, prep_dict, contour_slots, original_img, debug_dir="outputs/debug_steps"):
    """Saves intermediate OpenCV processing outputs for inspection."""
    os.makedirs(debug_dir, exist_ok=True)
    base_name = os.path.splitext(filename)[0]

    cv2.imwrite(os.path.join(debug_dir, f"{base_name}_1_enhanced.jpg"), prep_dict["enhanced"])
    cv2.imwrite(os.path.join(debug_dir, f"{base_name}_2_edges.jpg"), prep_dict["edges"])
    cv2.imwrite(os.path.join(debug_dir, f"{base_name}_3_morph.jpg"), prep_dict["morph_closed"])

    contour_vis = original_img.copy()
    for (x1, y1, x2, y2) in contour_slots:
        cv2.rectangle(contour_vis, (x1, y1), (x2, y2), (255, 0, 255), 2)
    cv2.imwrite(os.path.join(debug_dir, f"{base_name}_4_contours.jpg"), contour_vis)

def draw_final_annotations(image, slot_results, vehicles, stats):
    """Draws color-coded slots (Green=Vacant, Red=Occupied), vehicle boxes, and stats banner."""
    output = image.copy()
    overlay = image.copy()

    # 1. Draw Parking Slots
    for slot in slot_results:
        x1, y1, x2, y2 = slot["bbox"]
        # Red (0, 0, 255) for Occupied | Green (0, 255, 0) for Vacant
        color = (0, 0, 255) if slot["occupied"] else (0, 255, 0)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        label = f"#{slot['slot_id']}"
        cv2.putText(output, label, (x1 + 5, y1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # Blend semi-transparent overlay
    cv2.addWeighted(overlay, 0.30, output, 0.70, 0, output)

    # 2. Draw YOLO Detected Vehicle Bounding Boxes
    for veh in vehicles:
        vx1, vy1, vx2, vy2 = veh["bbox"]
        cv2.rectangle(output, (vx1, vy1), (vx2, vy2), (255, 200, 0), 1)

    # 3. Draw Top Occupancy Statistics Dashboard
    banner_h = 45
    cv2.rectangle(output, (10, 10), (650, 10 + banner_h), (20, 20, 20), -1)
    cv2.rectangle(output, (10, 10), (650, 10 + banner_h), (255, 255, 255), 1)

    stats_text = (
        f"Total Slots: {stats['total']}  |  "
        f"Vacant: {stats['vacant']}  |  "
        f"Occupied: {stats['occupied']} ({stats['occupancy_rate']}%)"
    )
    cv2.putText(output, stats_text, (20, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    return output
