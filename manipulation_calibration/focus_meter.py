import cv2

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    raise SystemExit("Cannot open /dev/video0")

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())

peak = 0.0
print("Focus meter running. Press 'q' in the window to quit, 'r' to reset peak.", flush=True)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    roi = gray[h // 5 : 4 * h // 5, w // 5 : 4 * w // 5]
    sharpness = cv2.Laplacian(roi, cv2.CV_64F).var()
    if sharpness > peak:
        peak = sharpness

    corners, ids, _ = detector.detectMarkers(gray)
    detected = set()
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        detected = set(ids.flatten().tolist())
    ok_42 = 42 in detected
    ok_43 = 43 in detected

    # Draw center ROI box
    cv2.rectangle(frame, (w // 5, h // 5), (4 * w // 5, 4 * h // 5), (255, 255, 0), 1)

    color = (0, 255, 0) if sharpness >= peak * 0.92 and peak > 0 else (0, 200, 255)
    cv2.putText(
        frame,
        f"Sharpness: {sharpness:6.1f}  (Peak: {peak:6.1f})",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        color,
        2,
    )
    cv2.putText(
        frame,
        f"ArUco 42: {'OK' if ok_42 else '--'}  43: {'OK' if ok_43 else '--'}   [r=reset peak, q=quit]",
        (15, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0) if (ok_42 or ok_43) else (0, 140, 255),
        2,
    )

    cv2.imshow("APPAS Focus Meter", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("r"):
        peak = sharpness

cap.release()
cv2.destroyAllWindows()
