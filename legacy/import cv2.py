import cv2
import numpy as np

color_ranges = {
    "yellow": ([20, 100, 100], [30, 255, 255]),
    "red": ([0, 120, 70], [10, 255, 255]),
    "blue": ([100, 150, 0], [140, 255, 255]),
    "green": ([40, 70, 70], [80, 255, 255]),
    "orange": ([10, 100, 100], [20, 255, 255]),
    "purple": ([130, 50, 50], [160, 255, 255]),
    "pink": ([160, 100, 100], [170, 255, 255]),
    "cyan": ([85, 100, 100], [95, 255, 255]),
    "brown": ([10, 100, 20], [20, 255, 200]),
    "white": ([0, 0, 200], [180, 30, 255]),
    "black": ([0, 0, 0], [180, 255, 30]),
    "gray": ([0, 0, 40], [180, 20, 200])
}


def detect_shape(contour):
    approx = cv2.approxPolyDP(contour, 0.04 * cv2.arcLength(contour, True), True)
    if len(approx) == 3:
        return "Triangle"
    elif len(approx) == 4:
        x, y, w, h = cv2.boundingRect(approx)
        aspect_ratio = float(w) / h
        return "Square" if 0.95 <= aspect_ratio <= 1.05 else "Rectangle"
    elif len(approx) > 6:
        return "Circle"
    else:
        return "Polygon"

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    for color_name, (lower, upper) in color_ranges.items():
        lower = np.array(lower)
        upper = np.array(upper)

        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))  # clean noise

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            # Focus only on the largest contour (main subject)
            cnt = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(cnt)
            if area > 2000:  # ignore small fragments
                shape = detect_shape(cnt)
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, f"{color_name} {shape}", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Clean Color + Shape Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('z'):
        break

cap.release()
cv2.destroyAllWindows()
