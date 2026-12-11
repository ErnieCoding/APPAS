# APPAS project page

Static site (HTML + CSS + JS, no build step), published to **https://erniecoding.github.io/APPAS/** by
[`.github/workflows/pages.yml`](../.github/workflows/pages.yml) on every push to `main` that touches `website/`.

```
index.html              the page
static/css/style.css    NYU-violet theme
static/js/data.js       chart data (from data/runs and the calibration logs)
static/js/main.js       Chart.js charts, lazy demo videos, nav, BibTeX copy
static/img/             figures (optimized)
static/videos/          demo composites (H.264, 1080p) + poster frames
static/pdf/             final presentation
scripts/make_videos.sh  rebuilds the demo composites from demo/ (not published)
raw/                    local sources only, gitignored (deck media)
```

Only `index.html`, `.nojekyll` and `static/` are published.

## Preview locally

```bash
python3 -m http.server 8765 --directory website
```

Then open http://localhost:8765.

## First deploy (one time)

1. On GitHub: **ErnieCoding/APPAS → Settings → Pages → Build and deployment → Source: GitHub Actions**.
2. Push `main`. The **Deploy website** workflow (Actions tab) publishes the page in about a minute.

## Updating

Edit files under `website/`, commit and push to `main`; the workflow redeploys. After changing CSS or JS,
bump the `?v=N` suffix on their links in `index.html` so browsers fetch the new files.

## Demo videos

`scripts/make_videos.sh` re-cuts the 2x2 composites (third-person | overhead / navigation map | wrist) from `demo/`
(gitignored). The iPad and dashboard recordings are synced with offsets found by motion cross-correlation
(Demo 1 +26.4 s, Demo 2 −12.0 s, Demo 3 +2.2 s). The "new part dropped" banners use the times the overhead
mapper first saw each new part in the recorded runs.
