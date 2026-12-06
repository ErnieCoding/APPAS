# SAM 3 + USB webcam (U20CAM-1080) on an Apple M1 Mac — screws and hex nuts

## Overview (7 steps)
1. Install Python 3.12 (Homebrew) and make a venv.
2. pip install torch, torchvision, transformers, opencv-python, pillow.
3. Get access to the gated SAM 3 weights on Hugging Face (request access, make a read token, `hf auth login`).
4. Check which camera number is your USB cam (`check_camera.py`) and allow camera permission for Terminal.
5. Test on one photo (`test_photo.py`).
6. Run the live camera (`live_cam.py`): press SPACE to segment the current picture.
7. Tune confidence / prompts if needed.

## Why the Hugging Face "transformers" version (not the official repo)
- Official repo `facebookresearch/sam3` README: requires Python 3.12+, PyTorch 2.7+, and a CUDA-compatible GPU (CUDA 12.6+). Its code imports `triton` (NVIDIA only) -> "No module named 'triton'" on Mac (issues #179, #597). Mac/MPS/CPU support exists only in open, unmerged pull requests (#400, #482, #627). Not a good path.
- `transformers` (>=5.0) has `Sam3Model` / `Sam3Processor`. No triton, works on CPU; MPS fixes for SAM3 were merged (transformers PR #43042). HF's own Apple Silicon doc says MPS works with the normal torch install.
- transformers 5.x requires Python >= 3.11. macOS's built-in python3 is 3.9 -> too old, so install Python 3.12.
- Current Mac torch wheels (2.11.0, cp312 arm64) need macOS 14+.

## Step 1 — Python 3.12 + venv
    # install Homebrew first if missing: https://brew.sh
    brew install python@3.12
    mkdir ~/sam3 && cd ~/sam3
    python3.12 -m venv venv
    source venv/bin/activate          # run this every time you open a new Terminal
    python --version                  # should say 3.12.x

## Step 2 — install packages
    pip install --upgrade pip
    pip install torch torchvision "transformers>=5.0" opencv-python pillow numpy
    python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
    # prints something like: 2.11.0 True   (True = Mac GPU usable)

## Step 3 — Hugging Face access (free)
1. Make an account at https://huggingface.co and log in.
2. Open https://huggingface.co/facebook/sam3 -> fill the form / click "Agree and access repository" (Meta licence). Approval can take minutes to hours; the page says "You have been granted access".
3. https://huggingface.co/settings/tokens -> Create new token -> type "Read" -> copy it (starts with hf_).
4. In Terminal (venv active):  `hf auth login`  -> paste the token (nothing shows while pasting) -> Enter. Say n to git credential.
5. Check: `hf auth whoami`.
First run of a script downloads ~3 GB (needs the access from step 2, else a 401/403 "gated repo" error).

## Step 4 — camera check
    python check_camera.py
Look at camera_0.jpg, camera_1.jpg... Open them (Finder). Note the number that shows the USB cam; put it into `CAMERA_INDEX` in live_cam.py. Built-in Mac camera is usually 0 and the USB cam 1, but not guaranteed (an iPhone via Continuity Camera can also appear).
macOS permission: first time, macOS asks "Terminal would like to access the camera" -> Allow. If you clicked Don't Allow: System Settings > Privacy & Security > Camera > switch Terminal on (or iTerm / VS Code if you use those), then restart Terminal.

## Step 5 — test on a photo
Take a photo of your screws and nuts on a plain background (good light), save as screws.jpg in ~/sam3.
    python test_photo.py screws.jpg
Output: result.jpg (green = screw, blue = hex nut, with scores). Prints counts.

## Step 6 — live camera
    python live_cam.py
Two windows open: "Live camera" and "SAM 3 result". Click the camera window, then SPACE = segment this picture, a = auto mode on/off, q = quit. The window freezes while SAM 3 thinks.

## Honest speed on M1
- The model is 0.9B parameters and always works on a 1008x1008 image (the processor resizes everything to that), so shrinking the camera picture does NOT make the AI itself faster.
- Not real time. Expect several seconds per picture (one community test on an M2: ~6.5 s on MPS vs ~11 s on CPU for the official-repo MPS port; I could not test on M1 — treat as a rough guide). So SPACE-to-segment is the right design.
- Needs ~4 GB+ RAM free for the model (float32). 8 GB Macs work but close other apps.
- Docs say lower resolution (config.image_size=560) is faster but may reduce accuracy; not used here to keep it simple.

## Troubleshooting
- `No module named transformers` / `cannot import Sam3Model`: venv not active (`source venv/bin/activate`) or transformers < 5: `pip install -U "transformers>=5.0"`.
- Python too old / pip can't find torch: `python --version` must be 3.11+ (use 3.12 via Homebrew).
- 401 / 403 / "gated repo" / "access to model facebook/sam3 is restricted": request not yet approved, or not logged in -> `hf auth whoami`, redo step 3.
- Errors mentioning `mps` / "not implemented for MPS" / wrong results on MPS: edit DEVICE = "cpu" at the top of the script (slower but safest). The scripts already set PYTORCH_ENABLE_MPS_FALLBACK=1.
- Out of memory / Mac freezes: quit other apps, use DEVICE = "cpu".
- "Cannot open camera" / black or no picture: camera permission (step 4), wrong CAMERA_INDEX, another app (Zoom, Photo Booth) using the camera, or try another USB port / unplug-replug.
- Nothing found (count 0): lower CONFIDENCE to 0.3, better light, plain background, camera closer; try prompts like "metal screw", "hex nut", "bolt".
- Screws and nuts confused or double-counted: raise CONFIDENCE to 0.6-0.7; objects touching or overlapping merge/split more.
- Window does not respond to keys: click on the "Live camera" window first.
- Live picture lags after segmenting: normal (old camera frames in queue); the script drops 5 old frames before each segment.

## Verification done on the box (Linux, CPU, not his Mac)
- Installed torch 2.15 CPU + transformers 5.26.0 + opencv: `from transformers import Sam3Model, Sam3Processor` imports OK; API signatures checked (`Sam3Model.forward(pixel_values|vision_embeds, input_ids, attention_mask, text_embeds...)`, `get_vision_features`, `Sam3Processor.post_process_instance_segmentation(outputs, threshold, mask_threshold, target_sizes)`).
- Weights are gated (can't download), so ran test_photo.py and live_cam.py end-to-end (with fake camera) using a RANDOM untrained Sam3Model + CLIP tokenizer via `verify_mock.py`: code paths (vision-embed reuse, text prompts, post-processing, mask painting, labels, counts, key handling) run without errors. Real accuracy/MPS behavior on his M1 NOT tested.
