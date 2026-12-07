# test_photo.py - find screws and hex nuts in ONE photo with SAM 3 and save a picture with colored masks.
# How to run:  python test_photo.py my_photo.jpg      (or just: python test_photo.py   -> uses screws.jpg)

# ---------- 1. Imports (tools we borrow from other people's code) ----------
import os                                   # lets us set a setting for the computer ("environment variable")
import sys                                  # lets us read what the user typed after the script name
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"   # if the Mac GPU can't do some step, quietly use the CPU for that step (must be set BEFORE importing torch)
import numpy as np                          # numpy = fast tables of numbers (images are tables of numbers)
import cv2                                  # OpenCV = drawing on images and saving them
import torch                                # PyTorch = the engine that runs the AI model
from PIL import Image                       # Pillow = opens image files
from transformers import Sam3Model, Sam3Processor   # the SAM 3 model and its "translator" for images/text

# ---------- 2. Settings you can change ----------
PHOTO = sys.argv[1] if len(sys.argv) > 1 else "screws.jpg"   # photo name: the word typed after the script name, or screws.jpg
OUTPUT = "result.jpg"                       # the picture we will save
PROMPTS = ["screw", "hex nut"]              # the words we ask SAM 3 to look for
COLORS = {"screw": (0, 200, 0),             # color per word, in BGR order (Blue, Green, Red): screw = green
          "hex nut": (255, 100, 0)}         # hex nut = blue-ish
CONFIDENCE = 0.5                            # how sure SAM 3 must be (0 to 1). Missing objects? try 0.3. Wrong objects? try 0.7
DEVICE = "auto"                             # "auto" = use CUDA ("cuda"), Mac GPU ("mps"), or "cpu". If you get errors, write "cpu"

# ---------- 3. Choose where the AI runs ----------
if DEVICE == "auto":                                          # if we are allowed to choose automatically...
    if torch.cuda.is_available():                             # ...prefer NVIDIA CUDA GPU if available
        DEVICE = "cuda"
    elif torch.backends.mps.is_available():                   # ...otherwise use the Mac GPU if it exists
        DEVICE = "mps"
    else:
        DEVICE = "cpu"                                        # ...fallback to CPU
print("Running on:", DEVICE)                                  # tell the user what was chosen

# ---------- 4. Load the model (the first time this downloads about 3 GB, so wait) ----------
model = Sam3Model.from_pretrained("facebook/sam3").to(DEVICE)   # download/load the brain and move it to the chosen device
model.eval()                                                  # tell the model "we are only using you, not training you"
processor = Sam3Processor.from_pretrained("facebook/sam3")    # load the translator (turns pictures and words into numbers)

# ---------- 5. Open the photo ----------
image = Image.open(PHOTO).convert("RGB")                      # open the photo and make sure it has 3 color channels
print("Photo size (width, height):", image.size)              # show the photo size

# ---------- 6. Let the model look at the photo ONCE ----------
img_inputs = processor(images=image, return_tensors="pt").to(DEVICE)   # turn the photo into numbers for the model
with torch.no_grad():                                         # no_grad = "don't remember things for training", saves memory
    vision = model.get_vision_features(pixel_values=img_inputs.pixel_values)   # the slow part: the model studies the photo

# ---------- 7. Prepare the picture we will draw on ----------
canvas = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)     # OpenCV uses BGR colors, so convert RGB -> BGR
overlay = canvas.copy()                                       # a copy where we paint the colored masks
labels_to_draw = []                                           # we remember the labels and draw them last (so they stay on top)

# ---------- 8. Ask for each word (screw, hex nut) ----------
for word in PROMPTS:                                          # repeat for "screw", then "hex nut"
    text_inputs = processor(text=word, return_tensors="pt").to(DEVICE)   # turn the word into numbers
    with torch.no_grad():                                     # again: no training memory
        outputs = model(vision_embeds=vision, **text_inputs)  # reuse the photo study and ask: "where is <word>?"
    result = processor.post_process_instance_segmentation(    # turn raw numbers into masks, boxes and scores
        outputs,
        threshold=CONFIDENCE,                                 # throw away guesses below our confidence setting
        mask_threshold=0.5,                                   # a pixel counts as "inside the object" above this value
        target_sizes=img_inputs.get("original_sizes").tolist(),   # give masks back at the original photo size
    )[0]                                                      # [0] = the result for our one photo
    masks = result["masks"].cpu().numpy().astype(bool)        # masks: one True/False picture per object found
    boxes = result["boxes"].cpu().numpy()                     # boxes: x1, y1, x2, y2 rectangle per object
    scores = result["scores"].cpu().numpy()                   # scores: confidence per object
    print(f"{word}: found {len(masks)}")                      # print the count, e.g. "screw: found 7"
    for mask, box, score in zip(masks, boxes, scores):        # go through each found object
        overlay[mask] = COLORS[word]                          # paint that object's pixels with the word's color
        labels_to_draw.append((word, box, score))             # save the label to draw later

# ---------- 9. Draw: semi-transparent masks + labels ----------
canvas = cv2.addWeighted(overlay, 0.5, canvas, 0.5, 0)        # blend painted copy and original 50/50 = see-through colors
for word, box, score in labels_to_draw:                       # now draw each label
    x1, y1 = int(box[0]), int(box[1])                         # top-left corner of the box
    cv2.putText(canvas, f"{word} {score:.2f}", (x1, max(y1 - 5, 15)),   # write "screw 0.87" just above the object
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[word], 2)         # font, size, color, thickness

# ---------- 10. Save ----------
cv2.imwrite(OUTPUT, canvas)                                   # write the finished picture to disk
print("Saved:", OUTPUT)                                       # tell the user where it is
