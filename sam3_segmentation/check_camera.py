# check_camera.py - find which camera number (index) is your USB webcam.
# It tries camera numbers 0-4, saves one picture from each that works (camera_0.jpg, camera_1.jpg ...). Open them to see which is which.
import cv2                                          # OpenCV: camera access

for index in range(5):                              # try camera numbers 0, 1, 2, 3, 4
    cap = cv2.VideoCapture(index)                   # try to open camera number "index"
    if not cap.isOpened():                          # could not open?
        print(f"Camera {index}: not available")     # say so
        continue                                    # go to the next number
    for _ in range(10):                             # cameras need a moment to adjust brightness: read 10 pictures
        ok, frame = cap.read()                      # read one picture
    if ok:                                          # last read worked?
        h, w = frame.shape[:2]                      # picture height and width
        cv2.imwrite(f"camera_{index}.jpg", frame)   # save it so you can look at it
        print(f"Camera {index}: works, {w}x{h}, saved camera_{index}.jpg")   # report
    else:                                           # opened but gave no picture
        print(f"Camera {index}: opened but no picture (check camera permission)")   # likely permission problem
    cap.release()                                   # let go of the camera
