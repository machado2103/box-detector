import cv2
import numpy as np

# ── CONFIG ─────────────────────────────────────────────────────────────────
VIDEO_PATH = "boxes-best-amazon.mp4"

# ── WINDOWS & TRACKBARS ────────────────────────────────────────────────────

# --- Window 1: ROI / Hough tuning ---
cv2.namedWindow("ROI Controls")
cv2.createTrackbar("Hough Threshold", "ROI Controls", 120, 300, lambda x: None)
cv2.createTrackbar("Min Line Len",    "ROI Controls", 200, 800, lambda x: None)
cv2.createTrackbar("Max Line Gap",    "ROI Controls",  30, 200, lambda x: None)
cv2.createTrackbar("Angle Min",       "ROI Controls",  20,  90, lambda x: None)
cv2.createTrackbar("Angle Max",       "ROI Controls",  60,  90, lambda x: None)

# --- Window 2: Box detection / Canny tuning ---
cv2.namedWindow("Canny Controls")
cv2.createTrackbar("Canny Low",       "Canny Controls",  40, 300, lambda x: None)
cv2.createTrackbar("Canny High",      "Canny Controls", 120, 500, lambda x: None)
cv2.createTrackbar("Min Area x100",   "Canny Controls",  50, 300, lambda x: None)

# ── VIDEO ──────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"Cannot open: {VIDEO_PATH}")
    exit(1)

fps     = cap.get(cv2.CAP_PROP_FPS)
wait_ms = max(1, int(1000 / fps))
W       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Video: {W}x{H} @ {fps:.0f}fps")
print("SPACE=pause | R=restart | L=toggle ROI lock | Q=quit")

paused     = False
roi_locked = False      # once you're happy with ROI, press L to lock it
roi_poly   = None       # will hold the belt polygon once detected

def find_belt_lines(gray, hough_thresh, min_len, max_gap, angle_min, angle_max):
    """Find the two dominant diagonal lines that define the conveyor belt edges."""
    edges = cv2.Canny(gray, 30, 80)
    lines = cv2.HoughLinesP(edges,
                             rho=1,
                             theta=np.pi / 180,
                             threshold=hough_thresh,
                             minLineLength=min_len,
                             maxLineGap=max_gap)
    if lines is None:
        return [], edges

    filtered = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if angle_min <= angle <= angle_max:
            filtered.append(line[0])

    return filtered, edges


def belt_roi_polygon(lines, W, H):
    """
    From the filtered belt lines, compute a convex polygon that covers
    the belt surface between the two edge lines.
    Returns a polygon array or None.
    """
    if len(lines) < 2:
        return None

    # Sort lines by their average Y position (top line vs bottom line)
    lines_sorted = sorted(lines, key=lambda l: (l[1] + l[3]) / 2)

    top_line    = lines_sorted[0]
    bottom_line = lines_sorted[-1]

    # Extend each line to the full frame width for a clean polygon
    def extend_line(x1, y1, x2, y2, width):
        if x2 == x1:
            return (x1, 0), (x1, H)
        m = (y2 - y1) / (x2 - x1)
        b = y1 - m * x1
        lx, rx = 0, width
        return (int(lx), int(m * lx + b)), (int(rx), int(m * rx + b))

    tl, tr = extend_line(*top_line,    W)
    bl, br = extend_line(*bottom_line, W)

    # Polygon: top-left → top-right → bottom-right → bottom-left
    poly = np.array([tl, tr, br, bl], dtype=np.int32)
    return poly


# ── pre-loop state ─────────────────────────────────────────────────────────
belt_lines     = []
exclusion_poly = None

while True:
    # ── TRACKBAR VALUES ────────────────────────────────────────────────────
    hough_thresh = cv2.getTrackbarPos("Hough Threshold", "ROI Controls")
    min_len      = cv2.getTrackbarPos("Min Line Len",    "ROI Controls")
    max_gap      = cv2.getTrackbarPos("Max Line Gap",    "ROI Controls")
    angle_min    = cv2.getTrackbarPos("Angle Min",       "ROI Controls")
    angle_max    = cv2.getTrackbarPos("Angle Max",       "ROI Controls")
    canny_low    = cv2.getTrackbarPos("Canny Low",       "Canny Controls")
    canny_high   = cv2.getTrackbarPos("Canny High",      "Canny Controls")
    min_area     = cv2.getTrackbarPos("Min Area x100",   "Canny Controls") * 100

    # ── FRAME ──────────────────────────────────────────────────────────────
    if not paused:
        ret, frame = cap.read()
        if not ret:
            print("End of video — restarting.")
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

    display  = frame.copy()
    gray     = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ── STAGE 1: BELT ROI ──────────────────────────────────────────────────
    if not roi_locked:
        belt_lines, hough_edges = find_belt_lines(
            gray, hough_thresh, min_len, max_gap, angle_min, angle_max)

        # Draw all detected belt lines in blue
        for x1, y1, x2, y2 in belt_lines:
            cv2.line(display, (x1, y1), (x2, y2), (255, 100, 0), 2)

        roi_poly = belt_roi_polygon(belt_lines, W, H)

    # Draw ROI polygon
    if roi_poly is not None:
        color = (0, 255, 255) if roi_locked else (0, 200, 255)
        cv2.polylines(display, [roi_poly], isClosed=True, color=color, thickness=2)
        status_roi = "ROI LOCKED" if roi_locked else "ROI preview — press L to lock"
        cv2.putText(display, status_roi, (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    # ── STAGE 2: BOX DETECTION inside ROI ─────────────────────────────────
    box_count = 0

    if roi_poly is not None:
        # Create mask from ROI polygon
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(mask, [roi_poly], 255)

        # ── ERODE mask inward so ROI boundary edges are NOT inside the
        #    detection area — prevents the polygon outline itself from
        #    being detected as a contour
        erode_k = np.ones((25, 25), np.uint8)
        mask    = cv2.erode(mask, erode_k, iterations=1)

        # ── EXCLUSION ZONE — black out the grey belt area on the left
        #    Adjust these points to match your video frame
        exclusion_poly = np.array([
            [0,   0],
            [320, 0],
            [220, H],
            [0,   H],
        ], dtype=np.int32)
        cv2.fillPoly(mask, [exclusion_poly], 0)

        # Apply mask to gray frame
        roi_gray = cv2.bitwise_and(gray, gray, mask=mask)

        # ── STAGE 2a: HSV mask — finds WHERE the cardboard boxes are ─────────
        LOWER_BROWN = np.array([0,  30, 173])
        UPPER_BROWN = np.array([51, 127, 255])

        hsv      = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hsv_mask = cv2.inRange(hsv, LOWER_BROWN, UPPER_BROWN)

        # Apply ROI to HSV mask
        hsv_mask = cv2.bitwise_and(hsv_mask, hsv_mask, mask=mask)

        # Fill label holes and remove tiny noise
        close_k  = np.ones((40, 40), np.uint8)
        hsv_mask = cv2.morphologyEx(hsv_mask, cv2.MORPH_CLOSE, close_k)
        open_k   = np.ones((10, 10), np.uint8)
        hsv_mask = cv2.morphologyEx(hsv_mask, cv2.MORPH_OPEN,  open_k)

        # ── STAGE 2b: Canny — runs ONLY inside HSV-confirmed regions ─────────
        # Mask the gray frame to only cardboard areas
        cardboard_gray = cv2.bitwise_and(roi_gray, roi_gray, mask=hsv_mask)

        filtered  = cv2.bilateralFilter(cardboard_gray, d=9, sigmaColor=75, sigmaSpace=75)
        edges_box = cv2.Canny(filtered, canny_low, canny_high)

        # Close small gaps in edges
        close_k2  = np.ones((5, 5), np.uint8)
        edges_box = cv2.morphologyEx(edges_box, cv2.MORPH_CLOSE, close_k2)

        # Find contours
        contours, _ = cv2.findContours(edges_box, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue

            rect              = cv2.minAreaRect(cnt)
            box_pts           = cv2.boxPoints(rect)
            box_pts           = np.int32(box_pts)
            center, (w, h), angle = rect
            cx, cy            = int(center[0]), int(center[1])

            if min(w, h) < 20:
                continue
            aspect = max(w, h) / max(min(w, h), 1)
            if aspect > 5.0:
                continue

            box_count += 1

            # Bounding box
            cv2.drawContours(display, [box_pts], 0, (0, 255, 0), 2)

            # Center
            cv2.circle(display, (cx, cy), 6, (0, 0, 255), -1)
            cv2.putText(display, f"({cx},{cy})",
                        (cx + 8, cy - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

            # Angle
            cv2.putText(display, f"{angle:.0f}deg",
                        (cx + 8, cy + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 200, 0), 1)

            # Corners inside this box ROI
            bx, by, bw, bh = cv2.boundingRect(cnt)
            pad  = 5
            rx1  = max(0, bx - pad)
            ry1  = max(0, by - pad)
            rx2  = min(W, bx + bw + pad)
            ry2  = min(H, by + bh + pad)
            roi_corner = gray[ry1:ry2, rx1:rx2]

            corners = cv2.goodFeaturesToTrack(
                roi_corner, maxCorners=4, qualityLevel=0.05, minDistance=15)

            if corners is not None:
                for corner in corners:
                    px = int(corner[0][0]) + rx1
                    py = int(corner[0][1]) + ry1
                    cv2.circle(display, (px, py), 5, (255, 0, 255), -1)

        # Show debug windows
        cv2.imshow("HSV Mask (cardboard)", hsv_mask)
        cv2.imshow("Edges inside ROI",     edges_box)

    # ── ROI FRAME — shows belt lines and polygon only ───────────────────────
    roi_display = frame.copy()

    if not roi_locked:
        for x1, y1, x2, y2 in belt_lines:
            cv2.line(roi_display, (x1, y1), (x2, y2), (255, 100, 0), 2)

    if roi_poly is not None:
        color = (0, 255, 255) if roi_locked else (0, 200, 255)
        cv2.polylines(roi_display, [roi_poly], isClosed=True, color=color, thickness=2)
        # Also show eroded mask boundary
        erode_vis = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(erode_vis, [roi_poly], 255)
        ek = np.ones((25, 25), np.uint8)
        erode_vis = cv2.erode(erode_vis, ek, iterations=1)
        contours_roi, _ = cv2.findContours(erode_vis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(roi_display, contours_roi, -1, (0, 255, 0), 1)

    if exclusion_poly is not None:
        cv2.polylines(roi_display, [exclusion_poly],
                      isClosed=True, color=(0, 0, 255), thickness=2)

    roi_status = "ROI LOCKED — L to unlock" if roi_locked else "ROI preview — L to lock"
    cv2.putText(roi_display, roi_status, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255) if roi_locked else (0, 200, 255), 2)
    cv2.putText(roi_display, "BLUE=belt lines  CYAN=ROI  GREEN=active area  RED=exclusion",
                (10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 2)
    cv2.putText(roi_display, "BLUE=belt lines  CYAN=ROI  GREEN=active area  RED=exclusion",
                (10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (30, 30, 30), 1)

    cv2.imshow("ROI View", roi_display)

    # ── BOX DETECTION FRAME — shows detections only ────────────────────────
    status = "PAUSED" if paused else "PLAYING"
    cv2.putText(display,
                f"{status} | Boxes:{box_count} | Canny:{canny_low}/{canny_high} | Area:{min_area}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(display,
                f"{status} | Boxes:{box_count} | Canny:{canny_low}/{canny_high} | Area:{min_area}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    cv2.putText(display, "GREEN=box  RED=center  MAGENTA=corners",
                (10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 2)
    cv2.putText(display, "GREEN=box  RED=center  MAGENTA=corners",
                (10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (30, 30, 30), 1)

    cv2.imshow("Box Detection", display)

    # ── KEYS ───────────────────────────────────────────────────────────────
    key = cv2.waitKey(wait_ms) & 0xFF
    if key == ord("q"):
        break
    elif key == ord(" "):
        paused = not paused
    elif key == ord("r"):
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    elif key == ord("l"):
        if roi_poly is not None:
            roi_locked = not roi_locked
            print(f"ROI {'LOCKED' if roi_locked else 'UNLOCKED'}")
        else:
            print("No ROI detected yet — tune Hough sliders first")

cap.release()
cv2.destroyAllWindows()