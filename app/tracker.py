"""SAM 2 click-to-select and video tracking.

Speed trick: SAM 2 runs on every `step`-th frame (keyframes); frames in between
are filled by warping the neighbouring keyframe masks with optical flow.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import threading
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch

from . import project as P

CHUNK = 90  # keyframes per SAM 2 session (bounds memory)

# Selection/tracking models, smallest to largest. Sizes are the checkpoint downloads. Hints come
# from the basketball-shirt benchmark (10 Dec 2026, 258 frames, overlap with a colour reference):
#   tiny 97.9% from 1 click, tracks in 40 s | small: 1 click gives ball or whole kid, 2 clicks too
#   base_plus 98.2% with 2 clicks (click + Alt-click), 72 s | large 98.0% from 1 click, 95 s
MODELS = {
    "tiny": {"label": "Tiny", "hint": "Fastest (tracks ~5x clip length)", "repo": "facebook/sam2.1-hiera-tiny", "mb": 156},
    "small": {"label": "Small", "hint": "Fast, may need extra clicks", "repo": "facebook/sam2.1-hiera-small", "mb": 184},
    "base_plus": {"label": "Base plus", "hint": "Most precise, ~1.8x slower tracking", "repo": "facebook/sam2.1-hiera-base-plus", "mb": 324},
    "large": {"label": "Large", "hint": "Accurate from one click, ~2.4x slower", "repo": "facebook/sam2.1-hiera-large", "mb": 898},
    "hq": {"label": "HQ-SAM 2", "hint": "Finest edges (Large + HQ)", "repo": "lkeab/hq-sam",
           "file": "sam2.1_hq_hiera_large.pt", "cfg": "configs/sam2.1/sam2.1_hq_hiera_l.yaml", "mb": 899,
           # Tested 10 Dec 2026 (torch 2.15, M-series Mac): returns near-empty masks (0.02% of the
           # frame) for a click or a box, on CPU and MPS, fp32, with/without post-processing, in a
           # clean process with the authors' own builder. Upstream: SysCV/sam-hq issue #160.
           "unavailable": "Doesn't work on this Mac yet: it returns empty selections"},
}
DEFAULT_MODEL = "tiny"
HQ_DIR = Path(__file__).parent / "vendor" / "hqsam2"

_img_lock = threading.Lock()  # click-to-select can run while a track is in progress
_vid_lock = threading.Lock()
_video = (None, None)  # (model key, predictor) - one loaded at a time to save memory
_image = (None, None)
_image_key = None


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _autocast():
    dev = device()
    if dev == "cpu":
        return torch.autocast("cpu", enabled=False)
    return torch.autocast(dev, dtype=torch.float16 if dev == "mps" else torch.bfloat16)


def model_of(project) -> str:
    m = project.state.get("model", DEFAULT_MODEL)
    return m if m in MODELS else DEFAULT_MODEL


def is_downloaded(key: str) -> bool:
    from huggingface_hub import try_to_load_from_cache
    info = MODELS[key]
    fname = info.get("file") or f"sam2.1_hiera_{key if key != 'base_plus' else 'base_plus'}.pt"
    return isinstance(try_to_load_from_cache(info["repo"], fname), str)


_hq_modules: dict = {}
_hq_swap = threading.RLock()


@contextlib.contextmanager
def _hq():
    """Build HQ-SAM 2 from its own copy of the `sam2` package. Both packages are called `sam2`,
    so swap them in sys.modules (and Hydra's config root) while building. The built model
    keeps references to its own modules, so it runs fine afterwards without the swap."""
    from hydra import initialize_config_dir, initialize_config_module
    from hydra.core.global_hydra import GlobalHydra
    with _hq_swap:
        ours = {k: v for k, v in sys.modules.items() if k == "sam2" or k.startswith("sam2.")}
        for k in ours:
            del sys.modules[k]
        sys.modules.update(_hq_modules)
        sys.path.insert(0, str(HQ_DIR))
        GlobalHydra.instance().clear()
        initialize_config_dir(config_dir=str(HQ_DIR / "sam2"), version_base="1.2")
        try:
            yield
        finally:
            sys.path.remove(str(HQ_DIR))
            _hq_modules.clear()
            _hq_modules.update({k: v for k, v in sys.modules.items() if k == "sam2" or k.startswith("sam2.")})
            for k in _hq_modules:
                del sys.modules[k]
            sys.modules.update(ours)
            GlobalHydra.instance().clear()
            initialize_config_module("sam2", version_base="1.2")


def _free(pred):
    del pred
    if device() == "mps":
        torch.mps.empty_cache()


def _video_predictor(key=DEFAULT_MODEL):
    global _video
    if _video[0] != key:
        old = _video[1]
        _video = (None, None)
        if old is not None:
            _free(old)
        info = MODELS[key]
        if key == "hq":
            from huggingface_hub import hf_hub_download
            ckpt = hf_hub_download(info["repo"], info["file"])
            with _hq():
                from sam2.build_sam import build_sam2_hq_video_predictor
                pred = build_sam2_hq_video_predictor(info["cfg"], ckpt, device=device())
        else:
            from sam2.sam2_video_predictor import SAM2VideoPredictor
            pred = SAM2VideoPredictor.from_pretrained(info["repo"], device=device())
        _video = (key, pred)
    return _video[1]


def _image_predictor(key=DEFAULT_MODEL):
    global _image, _image_key
    if _image[0] != key:
        old = _image[1]
        _image, _image_key = (None, None), None
        if old is not None:
            _free(old)
        info = MODELS[key]
        if key == "hq":
            from huggingface_hub import hf_hub_download
            ckpt = hf_hub_download(info["repo"], info["file"])
            with _hq():
                from sam2.build_sam import build_sam2
                from sam2.sam2_image_predictor import SAM2ImagePredictor
                pred = SAM2ImagePredictor(build_sam2(info["cfg"], ckpt, device=device()))
        else:
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            pred = SAM2ImagePredictor.from_pretrained(info["repo"], device=device())
        _image = (key, pred)
    return _image[1]


def warmup_image(key):
    with _img_lock:
        _image_predictor(key)


def warmup(key=DEFAULT_MODEL):
    with _img_lock:
        _image_predictor(key)
    with _vid_lock:
        _video_predictor(key)


def segment(project, frame: int, points: list, level: int | None = None, prev_logits=None):
    """Instant single-frame mask from click points [[x, y, label], ...] (normalised).

    One click is ambiguous (a shirt, or the person wearing it?), so SAM returns three
    candidates. They are ordered small -> large and `level` picks one; None lets SAM choose.
    Further clicks refine the previous result (prev_logits) instead of starting over.
    Returns (mask, level or None, logits to pass back as prev_logits)."""
    global _image_key
    pts = np.array([[p[0] * project.pw, p[1] * project.ph] for p in points], np.float32)
    lbl = np.array([int(p[2]) for p in points], np.int32)
    multi = len(pts) == 1
    mk = model_of(project)
    with _img_lock, torch.inference_mode(), _autocast():
        pred = _image_predictor(mk)
        key = (mk, project.id, frame)
        if _image_key != key:
            pred.set_image(project.proxy_frame(frame))
            _image_key = key
        mask_input = None if (multi or prev_logits is None) else prev_logits[None]
        masks, scores, logits = pred.predict(point_coords=pts, point_labels=lbl,
                                             multimask_output=multi, mask_input=mask_input)
    if not multi:
        return masks[0] > 0, None, logits[0]
    order = list(np.argsort([(m > 0).sum() for m in masks]))
    if level is None:
        best = int(np.argmax(scores))
        level = order.index(best)
    level = int(max(0, min(len(order) - 1, level)))
    k = int(order[level])
    return masks[k] > 0, level, logits[k]


def _session_dir(project, frames: list[int]) -> tempfile.TemporaryDirectory:
    td = tempfile.TemporaryDirectory(prefix="sam2chunk_")
    for k, fi in enumerate(frames):
        os.symlink(project.frame_path(fi), Path(td.name) / f"{k}.jpg")
    return td


def _run_chunk(project, frames, prompt_local, prompt, reverse, on_mask):
    """Track one object through `frames` (list of frame indices) with SAM 2."""
    mk = model_of(project)
    pred = _video_predictor(mk)
    td = _session_dir(project, frames)
    st = None
    try:
        st = pred.init_state(video_path=td.name, offload_video_to_cpu=False)
        if prompt[0] == "points":
            pts = np.array([[p[0] * project.pw, p[1] * project.ph] for p in prompt[1]], np.float32)
            lbl = np.array([int(p[2]) for p in prompt[1]], np.int32)
            pred.add_new_points_or_box(st, frame_idx=prompt_local, obj_id=1, points=pts, labels=lbl)
        else:
            pred.add_new_mask(st, frame_idx=prompt_local, obj_id=1, mask=prompt[1])
        for li, _ids, logits in pred.propagate_in_video(st, start_frame_idx=prompt_local, reverse=reverse):
            on_mask(frames[li], (logits[0, 0] > 0).cpu().numpy())
    finally:
        if st is not None:
            pred.reset_state(st)
            del st
        td.cleanup()
        if device() == "mps":
            torch.mps.empty_cache()


def _flow_fill(project, store, keys: list[int], progress):
    """Fill non-key frames by warping the nearest keyframe masks with DIS optical flow."""
    keys = sorted(keys)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    sw, sh = project.pw // 2, project.ph // 2
    gray_cache: dict[int, np.ndarray] = {}

    def gray(i):
        if i not in gray_cache:
            if len(gray_cache) > 16:
                gray_cache.pop(next(iter(gray_cache)))
            g = cv2.cvtColor(project.proxy_frame(i), cv2.COLOR_RGB2GRAY)
            gray_cache[i] = cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA)
        return gray_cache[i]

    gx, gy = np.meshgrid(np.arange(sw, dtype=np.float32), np.arange(sh, dtype=np.float32))

    def warp(src_i, dst_i):
        flow = dis.calc(gray(dst_i), gray(src_i), None)  # dst pixel -> where it is in src
        m = cv2.resize(store.get(src_i).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        w = cv2.remap(m, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.resize(w, (project.pw, project.ph), interpolation=cv2.INTER_LINEAR)

    keys = [k for k in keys if store.have[k]]
    if not keys:
        raise RuntimeError("Tracking lost the object on every frame")
    todo = [i for i in range(project.n) if not store.have[i]]
    for c, i in enumerate(todo):
        import bisect
        j = bisect.bisect_left(keys, i)
        prev_k = keys[j - 1] if j > 0 else None
        next_k = keys[j] if j < len(keys) else None
        if prev_k is not None and next_k is not None:
            t = (i - prev_k) / (next_k - prev_k)
            soft = (1 - t) * warp(prev_k, i) + t * warp(next_k, i)
        else:
            soft = warp(prev_k if prev_k is not None else next_k, i)
        store.set(i, soft > 0.5)
        if c % 8 == 0:
            progress(c / max(1, len(todo)))


class Cancelled(Exception):
    """Tracking was stopped because the selection changed or is no longer wanted."""


def track(project, oid: str, progress, step: int = 3, should_stop=lambda: False):
    """Track object `oid` through the whole clip. progress(fraction, message).
    should_stop() is polled every frame; when it returns True, Cancelled is raised."""
    obj = project.state["objects"][oid]
    c, points, n = obj["frame"], obj["points"], project.n
    seen = project.mask(oid, c)  # track exactly the selection shown, not a fresh guess from the clicks
    start_prompt = ("mask", seen) if seen is not None and seen.any() else ("points", points)
    keys = sorted({i for i in range(c % step, n, step)} | {c})
    ci = keys.index(c)
    # work on a private copy: the user may keep editing this selection while it tracks
    selection = (c, json.dumps(points), obj.get("level"))
    store = P.MaskStore(n, project.ph, project.pw)
    done = [0]
    total_keys = len(keys)

    def on_mask(fi, m):
        if should_stop():
            raise Cancelled()
        if not store.have[fi]:
            done[0] += 1
        store.set(fi, m)
        progress(0.85 * done[0] / total_keys, "Tracking keyframes")

    with _vid_lock, torch.inference_mode(), _autocast():
        # forward from the click
        start = ci
        prompt = start_prompt
        while start < len(keys):
            chunk = keys[start:start + CHUNK]
            _run_chunk(project, chunk, 0, prompt, False, on_mask)
            if start + CHUNK >= len(keys):
                break
            start = start + CHUNK - 1
            prompt = ("mask", store.get(keys[start]))
        # backward from the click
        end = ci
        prompt = start_prompt
        while end > 0:
            lo = max(0, end - CHUNK + 1)
            chunk = keys[lo:end + 1]
            _run_chunk(project, chunk, len(chunk) - 1, prompt, True, on_mask)
            if lo == 0:
                break
            end = lo
            prompt = ("mask", store.get(keys[end]))

    def fill_progress(f):
        if should_stop():
            raise Cancelled()
        progress(0.85 + 0.13 * f, "Filling in-between frames")

    _flow_fill(project, store, keys, fill_progress)
    progress(0.99, "Saving")
    with project.lock:
        o = project.state["objects"].get(oid)
        if o is None or (o["frame"], json.dumps(o["points"]), o.get("level")) != selection:
            raise Cancelled()  # the selection changed meanwhile; the new one is queued
        project.masks[oid] = store
        project.save_masks(oid)
        project.compute_track(oid)
