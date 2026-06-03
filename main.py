import cv2
import sys
import socket
import numpy as np

IPHONE_IP  = "192.168.1.98"
STREAM_URL = f"http://{IPHONE_IP}:8081/video"
FAIL_LIMIT         = 10
RECONNECT_ATTEMPTS = 3
RECONNECT_DELAY    = 2.0
min_area = 5000  #this is the tune based on the boxes size in the camera view


lower_blue = np.array([16, 46, 105])
upper_blue = np.array([120, 255, 234])

cv2.namedWindow("Threshold Canny")
cv2.createTrackbar("Lower", "Threshold Canny", 0, 500, lambda x: None)
cv2.createTrackbar("Upper", "Threshold Canny", 150, 500, lambda x: None)


def tcp_reachable(ip, port=8081, timeout=3):
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(timeout)
        s.connect((ip, port))
        s.close()
        return True
    except:
        return False

def open_stream(url):
    cap = cv2.VideoCapture(url)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap

print(f"Checking {IPHONE_IP}...")
if not tcp_reachable(IPHONE_IP):
    print("Host unreachable — check WiFi and app.")
    sys.exit(1)

cap = open_stream(STREAM_URL)
if not cap.isOpened():
    print("Could not open stream.")
    sys.exit(1)

print("Stream connected. Press Q to quit.")

fail_count = 0


def nothing(x): pass

while True:
    ret, frame = cap.read()

    if not ret:
        fail_count += 1
        print(f"Bad frame ({fail_count}/{FAIL_LIMIT})")
        if fail_count >= FAIL_LIMIT:
            print("Too many bad frames — attempting reconnect...")
            cap.release()
            reconnected = False
            for attempt in range(1, RECONNECT_ATTEMPTS + 1):
                print(f"  Reconnect attempt {attempt}/{RECONNECT_ATTEMPTS}...")
                import time; time.sleep(RECONNECT_DELAY)
                if tcp_reachable(IPHONE_IP):
                    cap = open_stream(STREAM_URL)
                    if cap.isOpened():
                        print("  Reconnected.")
                        fail_count = 0
                        reconnected = True
                        break
            if not reconnected:
                print("Could not reconnect — exiting.")
                cv2.destroyAllWindows()
                sys.exit(1)
        continue

    fail_count = 0

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray= cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(gray, 95,235)

    mask = cv2.inRange(hsv, lower_blue, upper_blue)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)


    # Remove small noise with morphological operations
    kernel = np.ones((10, 10), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)  # remove noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # fill holes

    # Find contours in the mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        if cv2.contourArea(cnt) < 7000:
            continue
        
        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect)
        box = np.int32(box)

        center, (w, h), angle = rect

        cv2.drawContours(frame, [box], 0, (0, 255, 0), 2)
        cv2.putText(frame, f"angle: {angle:.1f} deg",
                    (int(center[0]), int(center[1]) -10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        

    cv2.imshow("Contours", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()