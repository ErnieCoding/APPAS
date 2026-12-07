# live_cam.py - USB webcam + SAM 3. SAM 3 is slow on a Mac, so it does NOT run on every frame.
# You press a key to segment the current camera picture. Keys:  SPACE = segment now | a = auto on/off | q = quit
# How to run:  python live_cam.py

# ---------- 1. Imports ----------
import os                                   # for setting an environment variable
import time                                 # for measuring how long SAM 3 takes
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"   # let the Mac GPU hand hard steps to the CPU (set BEFORE importing torch)
import numpy as np                          # tables of numbers
import cv2                                  # OpenCV: camera, drawing, windows
import torch                                # the AI engine
from PIL import Image                       # image helper for the model
from transformers import Sam3Model, Sam3Processor   # SAM 3 and its translator

# ---------- 2. Settings you can change ----------
CAMERA_INDEX = 0                            # which camera: 0 or 1 or 2... (run check_camera.py to find the USB one)
PROMPTS = ["screw", "hex nut"]              # words SAM 3 looks for
COLORS = {"screw": (0, 200, 0),             # BGR colors: screw = green
          "hex nut": (255, 100, 0)}         # hex nut = blue-ish
CONFIDENCE = 0.5                            # how sure SAM 3 must be (0-1). Missing objects? try 0.3. Wrong ones? try 0.7
MAX_WIDTH = 640                             # shrink camera pictures to this width (less work for drawing masks)
DEVICE = "auto"                             # "auto" = CUDA, Mac GPU (MPS), or CPU. On errors, write "cpu"

# ---------- 3. Choose where the AI runs ----------
if DEVICE == "auto":                                          # automatic choice?
    if torch.cuda.is_available():                             # prefer NVIDIA CUDA GPU if available
        DEVICE = "cuda"
    elif torch.backends.mps.is_available():                   # otherwise Mac GPU if it exists
        DEVICE = "mps"
    else:
        DEVICE = "cpu"                                        # fallback to CPU
print("Running on:", DEVICE)                                  # show the choice

# ---------- 4. Load the model (first time downloads about 3 GB) ----------
model = Sam3Model.from_pretrained("facebook/sam3").to(DEVICE)   # load the brain onto the device
model.eval()                                                  # "only using, not training"
processor = Sam3Processor.from_pretrained("facebook/sam3")    # the translator
text_inputs = {w: processor(text=w, return_tensors="pt").to(DEVICE) for w in PROMPTS}   # turn each word into numbers ONCE (saves time later)

# ---------- 5. The function that does the real work ----------
def segment(frame):
    """Takes a camera picture (BGR), returns a picture with colored masks and counts."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)              # OpenCV is BGR, the model wants RGB
    image = Image.fromarray(rgb)                              # make it a Pillow image
    img_inputs = processor(images=image, return_tensors="pt").to(DEVICE)   # picture -> numbers
    with torch.no_grad():                                     # no training memory
        vision = model.get_vision_features(pixel_values=img_inputs.pixel_values)   # the slow part: study the picture once
    overlay = frame.copy()                                    # copy where we paint colors
    counts = {}                                               # will hold e.g. {"screw": 5, "hex nut": 3}
    for word in PROMPTS:                                      # for "screw", then "hex nut"
        with torch.no_grad():                                 # no training memory
            outputs = model(vision_embeds=vision, **text_inputs[word])   # ask "where is <word>?" reusing the picture study
        result = processor.post_process_instance_segmentation(   # raw numbers -> masks/boxes/scores
            outputs, threshold=CONFIDENCE, mask_threshold=0.5,
            target_sizes=img_inputs.get("original_sizes").tolist())[0]
        masks = result["masks"].cpu().numpy().astype(bool)    # True/False picture per object
        counts[word] = len(masks)                             # remember how many were found
        for mask in masks:                                    # for each object
            overlay[mask] = COLORS[word]                      # paint its pixels with the word's color
    out = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)        # blend 50/50 so the colors are see-through
    for i, word in enumerate(PROMPTS):                        # write the counts in the top-left corner
        cv2.putText(out, f"{word}: {counts[word]}", (10, 30 + 30 * i),   # one line per word
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS[word], 2)
    return out, counts                                        # give back the picture and the counts

def get_fresh_frame(cap):
    """The camera keeps old pictures in a queue. Throw some away so we get the newest one."""
    for _ in range(5):                                        # skip 5 old pictures
        cap.grab()                                            # grab = take a picture and drop it
    ok, frame = cap.read()                                    # now read the newest picture
    if not ok:                                                # camera failed?
        return None                                           # tell the caller
    h, w = frame.shape[:2]                                    # picture height and width
    if w > MAX_WIDTH:                                         # too big?
        frame = cv2.resize(frame, (MAX_WIDTH, int(h * MAX_WIDTH / w)))   # shrink, keeping the shape
    return frame                                              # give the picture back

# ---------- 6. Open the camera ----------
cap = cv2.VideoCapture(CAMERA_INDEX)                          # open the camera
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)                       # ask for 1280 wide (it may ignore this)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)                       # ask for 720 high
if not cap.isOpened():                                        # could not open?
    raise SystemExit("Cannot open camera. Run check_camera.py, then change CAMERA_INDEX.")   # stop with a clear message

auto_mode = False                                             # False = only segment when SPACE is pressed
result_img = None                                             # the last segmented picture (none yet)
print("Keys: SPACE = segment now | a = auto on/off | q = quit (click the camera window first)")   # remind the user

# ---------- 7. Main loop: show live video, react to keys ----------
while True:                                                   # repeat forever until q
    ok, live = cap.read()                                     # read one live picture
    if not ok:                                                # camera problem?
        print("Camera read failed.")                          # tell the user
        break                                                 # leave the loop
    shown = live.copy()                                       # copy so we can write help text on it
    cv2.putText(shown, f"SPACE=segment  a=auto({'ON' if auto_mode else 'off'})  q=quit",   # help text
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imshow("Live camera", shown)                          # show the live window
    key = cv2.waitKey(1) & 0xFF                               # check the keyboard for 1 millisecond
    if key == ord("q"):                                       # q pressed?
        break                                                 # quit
    if key == ord("a"):                                       # a pressed?
        auto_mode = not auto_mode                             # flip auto mode on/off
    if key == ord(" ") or auto_mode:                          # SPACE pressed, or auto mode is on?
        frame = get_fresh_frame(cap)                          # take a fresh, resized picture
        if frame is None:                                     # failed?
            continue                                          # try again
        start = time.time()                                   # start the stopwatch
        result_img, counts = segment(frame)                   # run SAM 3 (takes seconds - the window freezes meanwhile)
        print(f"{counts} in {time.time() - start:.1f} s")     # print counts and how long it took
    if result_img is not None:                                # if we have a result...
        cv2.imshow("SAM 3 result", result_img)                # ...show it in a second window

# ---------- 8. Clean up ----------
cap.release()                                                 # let go of the camera
cv2.destroyAllWindows()                                       # close the windows
