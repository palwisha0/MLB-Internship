def compute_ios(slot_box, vehicle_box):
    """Calculates Intersection over Slot Area (IoS)."""
    sx1, sy1, sx2, sy2 = slot_box
    vx1, vy1, vx2, vy2 = vehicle_box

    inter_x1 = max(sx1, vx1)
    inter_y1 = max(sy1, vy1)
    inter_x2 = min(sx2, vx2)
    inter_y2 = min(sy2, vy2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    slot_area = max(1, (sx2 - sx1) * (sy2 - sy1))
    return inter_area / slot_area

def analyze_occupancy(slots, vehicles, ios_threshold=0.30):
    """Determines whether each parking slot is occupied or vacant."""
    slot_results = []
    occupied_count = 0

    for idx, slot in enumerate(slots):
        is_occupied = False
        max_overlap = 0.0

        for veh in vehicles:
            overlap = compute_ios(slot, veh["bbox"])
            if overlap > max_overlap:
                max_overlap = overlap
            if overlap >= ios_threshold:
                is_occupied = True

        if is_occupied:
            occupied_count += 1

        slot_results.append({
            "slot_id": idx + 1,
            "bbox": slot,
            "occupied": is_occupied,
            "overlap": round(max_overlap, 2)
        })

    total_slots = len(slots)
    vacant_count = total_slots - occupied_count
    occupancy_rate = round((occupied_count / max(1, total_slots)) * 100, 1)

    stats = {
        "total": total_slots,
        "occupied": occupied_count,
        "vacant": vacant_count,
        "occupancy_rate": occupancy_rate
    }

    return slot_results, stats
