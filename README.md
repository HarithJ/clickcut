# Clickcut

A local, click-to-edit video editor. Open a clip, click an object, and Clickcut follows it through the whole video so you can recolor it, remove or replace the background, or pin text to it like it's painted on.

Everything runs on your own machine: no uploads, no accounts, no credits.

## What it does

- **Click to select.** Click an object to select it. Shift-click adds to the selection, Alt-click removes, ⌘-click starts a new one. `[` and `]` step between smaller and larger selections.
- **Automatic tracking.** Selections are tracked across the clip in the background with [SAM 2.1](https://github.com/facebookresearch/sam2), using keyframes every third frame and optical flow in between.
- **Recolor** to an exact HEX colour. Edges are snapped to the image with a guided filter, and "Catch nearby colour" picks up thin bits of the object, such as fabric showing between hair, that the selection missed.
- **Remove or replace the background** with a colour or an image.
- **Text that sticks to a surface.** Pinned text moves, rotates and scales with the object it's placed on, using feature tracking and a homography per frame. Drag it onto another object to re-pin it.
- **Export** to MP4, or to ProRes 4444 `.mov` with transparency.
- **Model picker**, set per project:

| Model | Download | Notes (measured on one test clip, Apple Silicon) |
|---|---|---|
| SAM 2.1 Tiny (default) | 156 MB | Fastest; tracks at about 5× the clip's length |
| SAM 2.1 Small | 184 MB | Fast, may need extra clicks |
| SAM 2.1 Base plus | 324 MB | Most precise, about 1.8× slower tracking |
| SAM 2.1 Large | 898 MB | Accurate from one click, about 2.4× slower |
| HQ-SAM 2 | 899 MB | Disabled: returns empty selections on Apple Silicon ([SysCV/sam-hq#160](https://github.com/SysCV/sam-hq/issues/160)) |

Models download from Hugging Face the first time you use them.

## Requirements

- macOS on Apple Silicon (tested). It falls back to CPU elsewhere, and CUDA should work but is untested.
- Python 3.10 or newer
- [ffmpeg](https://ffmpeg.org) on your `PATH` (`brew install ffmpeg`)

## Run it

```bash
git clone https://github.com/HarithJ/clickcut.git
cd clickcut
./run.sh
```

Then open http://127.0.0.1:8765. The first run creates a virtual environment and installs the dependencies.

Your projects are saved in `projects/` inside the folder.

## How it's built

- `app/server.py`: FastAPI server, background tracking queue, export
- `app/tracker.py`: model loading, click-to-mask, tracking
- `app/project.py`: project storage, masks, motion estimation for pinned text
- `app/render.py`: recolor, background, edge snapping, text rendering
- `app/static/`: the browser UI (plain HTML, CSS and JavaScript)

## License

MIT. See [LICENSE](LICENSE). `app/vendor/hqsam2/` is HQ-SAM 2, licensed under Apache-2.0.
