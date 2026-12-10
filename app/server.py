"""FastAPI backend for the click-to-edit video editor."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import project as P
from . import render as R
from . import tracker as T

app = FastAPI(title="AI Video Editor")
STATIC = Path(__file__).parent / "static"

# ---------------------------------------------------------------- jobs
jobs: dict[str, dict] = {}


def start_job(kind: str, fn, **info) -> str:
    jid = uuid.uuid4().hex[:8]
    jobs[jid] = {"id": jid, "kind": kind, "status": "running", "progress": 0.0, "message": "Starting", **info}

    def run():
        try:
            res = fn(lambda f, msg=None: jobs[jid].update(progress=float(f), **({"message": msg} if msg else {})))
            jobs[jid].update(status="done", progress=1.0, message="Done", result=res)
        except Exception as e:  # surface the error to the UI
            traceback.print_exc()
            jobs[jid].update(status="error", message=str(e))

    threading.Thread(target=run, daemon=True).start()
    return jid


@app.get("/api/jobs/{jid}")
def job(jid: str):
    if jid not in jobs:
        raise HTTPException(404)
    return jobs[jid]


# ---------------------------------------------------------------- automatic tracking
class AutoTracker:
    """Tracks selections in the background so users never have to.

    An object is *wanted* while it is untracked and either focused in the editor or has an
    edit attached. Wanted objects are queued (after a short delay, so a burst of refining
    clicks doesn't restart tracking each time); objects that stop being wanted are dropped,
    and a selection that changes mid-track is stopped and re-queued. One object at a time."""

    def __init__(self):
        self.cv = threading.Condition()
        self.pending: dict[tuple[str, str], float] = {}  # (pid, oid) -> start no earlier than
        self.current: tuple[str, str] | None = None
        self.stop_current = False
        self.status: dict[tuple[str, str], dict] = {}
        self.focus: dict[str, str | None] = {}
        threading.Thread(target=self._loop, daemon=True).start()

    @staticmethod
    def _edited(p, oid):
        return any(L.get("object") == oid for L in p.state["layers"])

    def _wanted(self, p, oid):
        o = p.state["objects"].get(oid)
        return bool(o) and not o.get("tracked") and (self.focus.get(p.id) == oid or self._edited(p, oid))

    def _queue(self, key, delay):
        self.pending[key] = time.time() + delay
        self.status[key] = {"state": "queued", "progress": 0.0, "message": "Getting ready to track"}

    def sync(self, p, changed: str | None = None, delay: float = 0.5):
        """Bring the queue in line with the project. `changed` = an object whose selection was
        just edited: restart it (after a pause for more clicks)."""
        with self.cv:
            if changed is not None:
                key = (p.id, changed)
                if self.current == key:
                    self.stop_current = True
                if self._wanted(p, changed):
                    self._queue(key, 1.2)
            for oid in p.state["objects"]:
                key = (p.id, oid)
                if self._wanted(p, oid):
                    if key not in self.pending and key != self.current:
                        self._queue(key, delay)
                else:
                    self.pending.pop(key, None)
                    if self.current == key:
                        self.stop_current = True
                    else:
                        self.status.pop(key, None)
            for key in [k for k in set(self.pending) | set(self.status) if k[0] == p.id and k[1] not in p.state["objects"]]:
                self.pending.pop(key, None)
                if key != self.current:
                    self.status.pop(key, None)
            if self.current and self.current[0] == p.id and self.current[1] not in p.state["objects"]:
                self.stop_current = True
            self.cv.notify()

    def set_focus(self, p, oid):
        self.focus[p.id] = oid
        self.sync(p, delay=0.6)

    def project_status(self, pid):
        with self.cv:
            return {k[1]: dict(v) for k, v in self.status.items() if k[0] == pid}

    def _loop(self):
        while True:
            with self.cv:
                while True:
                    now = time.time()
                    ready = [k for k, t in self.pending.items() if t <= now]
                    if ready:
                        key = min(ready, key=lambda k: self.pending[k])
                        del self.pending[key]
                        break
                    self.cv.wait(min(self.pending.values()) - now if self.pending else None)
                self.current, self.stop_current = key, False
                st = self.status.setdefault(key, {})
                st.update(state="tracking", progress=0.0, message="Loading the tracker")
            pid, oid = key
            try:
                p = P.get(pid)

                def progress(f, msg=None):
                    st.update(progress=float(f), **({"message": msg} if msg else {}))

                T.track(p, oid, progress, step=3, should_stop=lambda: self.stop_current)
                with p.lock:
                    if oid in p.state["objects"]:
                        p.state["objects"][oid]["tracked"] = True
                        p.save_state()
                with self.cv:
                    if key not in self.pending:
                        self.status.pop(key, None)
            except T.Cancelled:
                with self.cv:
                    if key not in self.pending:
                        self.status.pop(key, None)
            except Exception as e:  # keep the worker alive; show the error on the object
                traceback.print_exc()
                with self.cv:
                    self.status[key] = {"state": "error", "progress": 0.0, "message": str(e)}
            finally:
                with self.cv:
                    self.current = None


auto = AutoTracker()


def proj(pid: str) -> P.Project:
    try:
        return P.get(pid)
    except KeyError:
        raise HTTPException(404, "Project not found")


# ---------------------------------------------------------------- projects
@app.get("/api/projects")
def projects():
    return P.list_projects()


@app.post("/api/projects")
async def upload(file: UploadFile = File(...)):
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    tmp = Path(tempfile.mkstemp(suffix=suffix)[1])
    with tmp.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        p = P.create(tmp, Path(file.filename or "video").stem)
    except subprocess.CalledProcessError:
        raise HTTPException(400, "Could not read that video file")
    return p.summary()


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    p = proj(pid)
    auto.sync(p)  # e.g. edited-but-untracked selections from before auto-tracking existed
    return p.summary()


@app.delete("/api/projects/{pid}")
def delete_project(pid: str):
    proj(pid)
    P.delete(pid)
    return {"ok": True}


@app.get("/api/projects/{pid}/source")
def source(pid: str):
    return FileResponse(proj(pid).source)


@app.get("/api/fonts")
def fonts():
    return R.list_fonts()


# ---------------------------------------------------------------- frames
@app.get("/api/projects/{pid}/frame/{i}")
def frame(pid: str, i: int, raw: int = 0, v: int = 0):
    p = proj(pid)
    i = max(0, min(p.n - 1, i))
    headers = {"Cache-Control": "max-age=3600"}
    if raw:
        return FileResponse(p.frame_path(i), media_type="image/jpeg", headers=headers)
    rgb, alpha = R.render(p.proxy_frame(i), p, i, p.state["layers"])
    if alpha is not None:
        a = alpha[..., None]
        rgb = (rgb * a + R.checkerboard(*alpha.shape) * (1 - a)).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return Response(buf.tobytes(), media_type="image/jpeg", headers=headers)


def contours(mask: np.ndarray, W: int, H: int, max_n: int = 3):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = sorted(cs, key=cv2.contourArea, reverse=True)[:max_n]
    out = []
    for c in cs:
        if cv2.contourArea(c) < 30:
            continue
        fine = cv2.approxPolyDP(c, 1.0, True)[:, 0, :]
        coarse = cv2.approxPolyDP(c, 0.012 * cv2.arcLength(c, True), True)[:, 0, :]
        out.append({"path": (fine / [W, H]).round(4).tolist(), "handles": (coarse / [W, H]).round(4).tolist()})
    return out


@app.get("/api/projects/{pid}/overlay/{i}")
def overlay(pid: str, i: int):
    p = proj(pid)
    i = max(0, min(p.n - 1, i))
    objs = []
    for oid in p.state["objects"]:
        m = p.mask(oid, i)
        if m is None or not m.any():
            continue
        ys, xs = np.nonzero(m)
        objs.append({"id": oid, "contours": contours(m, p.pw, p.ph),
                     "bbox": [xs.min() / p.pw, ys.min() / p.ph, (xs.max() + 1) / p.pw, (ys.max() + 1) / p.ph]})
    texts = []
    for L in p.state["layers"]:
        if L["type"] == "text" and not L.get("hidden"):
            bb = R.text_bbox(L, p, i)
            if bb:
                texts.append({"id": L["id"], "bbox": bb})
    return {"frame": i, "objects": objs, "texts": texts}


# ---------------------------------------------------------------- objects
COLORS = ["#4F8CFF", "#FF5C8A", "#35D07F", "#FFB020", "#B07CFF", "#2ED3D3"]


class Prompt(BaseModel):
    frame: int
    points: list[list[float]]  # [x, y, label] normalised
    level: int | None = None   # one click: 0 = smallest of SAM's three options ... 2 = largest


_logits: dict[tuple[str, str], tuple[int, object]] = {}  # (project, object) -> (frame, last SAM logits)


@app.post("/api/projects/{pid}/objects")
def new_object(pid: str, body: Prompt):
    p = proj(pid)
    if not body.points:
        raise HTTPException(400, "Need at least one point")
    m, level, logits = T.segment(p, body.frame, body.points, body.level)
    if m.sum() < 0.0003 * m.size:
        raise HTTPException(422, "Nothing to select there. Try clicking nearer the middle of the thing you want.")
    # clicking the same thing again selects the existing selection instead of duplicating it
    for oid, o in p.state["objects"].items():
        em = p.mask(oid, body.frame)
        if em is not None and em.any():
            iou = (em & m).sum() / max(1, (em | m).sum())
            if iou > 0.8:
                auto.set_focus(p, oid)
                return p.summary() | {"selected": oid}
    with p.lock:
        oid = uuid.uuid4().hex[:6]
        k = len(p.state["objects"])
        names = {o["name"] for o in p.state["objects"].values()}
        n = k + 1
        while f"Object {n}" in names:
            n += 1
        p.state["objects"][oid] = {"id": oid, "name": f"Object {n}", "color": COLORS[k % len(COLORS)],
                                   "frame": body.frame, "points": body.points, "tracked": False}
    auto.focus[pid] = oid
    return _store_selection(p, oid, body, m, level, logits) | {"selected": oid}


@app.put("/api/projects/{pid}/objects/{oid}")
def update_object(pid: str, oid: str, body: Prompt):
    p = proj(pid)
    if oid not in p.state["objects"]:
        raise HTTPException(404)
    if not body.points:
        raise HTTPException(400, "Need at least one point")
    prev = _logits.get((p.id, oid))
    prev_logits = prev[1] if prev and prev[0] == body.frame and len(body.points) > 1 else None
    m, level, logits = T.segment(p, body.frame, body.points, body.level, prev_logits)
    return _store_selection(p, oid, body, m, level, logits)


def _store_selection(p, oid, body: Prompt, m, level, logits):
    _logits[(p.id, oid)] = (body.frame, logits)
    with p.lock:
        o = p.state["objects"][oid]
        o.update(frame=body.frame, points=body.points, tracked=False, level=level)
        s = p.store(oid)
        s.clear()
        s.set(body.frame, m)
        p.compute_track(oid)
        p.save_masks(oid)
        p.save_state()
    auto.sync(p, changed=oid)
    return p.summary()


class Rename(BaseModel):
    name: str


@app.patch("/api/projects/{pid}/objects/{oid}")
def rename_object(pid: str, oid: str, body: Rename):
    p = proj(pid)
    p.state["objects"][oid]["name"] = body.name[:40]
    p.save_state()
    return p.summary()


@app.delete("/api/projects/{pid}/objects/{oid}")
def delete_object(pid: str, oid: str):
    p = proj(pid)
    with p.lock:
        p.state["objects"].pop(oid, None)
        p.masks.pop(oid, None)
        p.tracks.pop(oid, None)
        p.state["layers"] = [L for L in p.state["layers"] if L.get("object") != oid or L["type"] == "text"]
        for L in p.state["layers"]:
            if L.get("object") == oid:
                L["object"] = None
        f = p.dir / "objects" / f"{oid}.npz"
        f.unlink(missing_ok=True)
        bump_layers(p)
        p.save_state()
    if auto.focus.get(pid) == oid:
        auto.focus[pid] = None
    auto.sync(p)
    return p.summary()


@app.post("/api/projects/{pid}/objects/{oid}/track")
def track_object(pid: str, oid: str):
    """Track (again) now, e.g. after an error."""
    p = proj(pid)
    if oid not in p.state["objects"]:
        raise HTTPException(404)
    with p.lock:
        p.state["objects"][oid]["tracked"] = False
        p.save_state()
    auto.focus[pid] = oid
    auto.sync(p, delay=0)
    return p.summary()


@app.get("/api/models")
def models():
    return [{"key": k, **{f: v[f] for f in ("label", "hint", "mb")}, "downloaded": T.is_downloaded(k),
             "unavailable": v.get("unavailable")} for k, v in T.MODELS.items()]


class ModelChoice(BaseModel):
    model: str


@app.put("/api/projects/{pid}/model")
def set_model(pid: str, body: ModelChoice):
    """Switch the project's selection model. Every selection is re-made from its original clicks
    with the new model; edited (or open) ones then re-track in the background."""
    p = proj(pid)
    if body.model not in T.MODELS:
        raise HTTPException(400, "Unknown model")
    if T.MODELS[body.model].get("unavailable"):
        raise HTTPException(409, T.MODELS[body.model]["unavailable"])
    if body.model == T.model_of(p):
        return p.summary()
    with p.lock:
        p.state["model"] = body.model
        p.save_state()
    T.warmup_image(body.model)  # load now (first use may download it)
    for oid, o in list(p.state["objects"].items()):
        try:
            m, level, logits = T.segment(p, o["frame"], o["points"], o.get("level") if len(o["points"]) == 1 else None)
        except Exception:
            traceback.print_exc()
            continue
        _logits[(p.id, oid)] = (o["frame"], logits)
        with p.lock:
            o.update(tracked=False, level=level)
            s = p.store(oid)
            s.clear()
            s.set(o["frame"], m)
            p.compute_track(oid)
            p.save_masks(oid)
    p.save_state()
    for oid in list(p.state["objects"]):
        auto.sync(p, changed=oid)  # stops a track still running on the old model, re-queues
    return p.summary()


class Focus(BaseModel):
    object: str | None = None


@app.put("/api/projects/{pid}/focus")
def set_focus(pid: str, body: Focus):
    """The editor tells us which selection is open, so it can start tracking right away
    and stop work on selections the user walked away from."""
    p = proj(pid)
    auto.set_focus(p, body.object if body.object in p.state["objects"] else None)
    return {"tracking": auto.project_status(pid)}


@app.get("/api/projects/{pid}/tracking")
def tracking(pid: str):
    proj(pid)
    return auto.project_status(pid)


# ---------------------------------------------------------------- layers
def bump_layers(p, client: str | None = None):
    """Layers changed: new version, remembering which editor window made the change."""
    p.state["layers_version"] = p.state.get("layers_version", 0) + 1
    p.layers_writer = client


@app.put("/api/projects/{pid}/layers")
def set_layers(pid: str, layers: list[dict], base: int | None = None, client: str | None = None):
    p = proj(pid)
    with p.lock:
        # an editor window working from an older copy (another tab, a stale page) must not
        # overwrite newer edits; its own rapid-fire saves are fine
        current = p.state.get("layers_version", 0)
        if base is not None and base != current and getattr(p, "layers_writer", None) != client:
            return JSONResponse(status_code=409, content={
                "detail": "This project was changed in another window. Showing the latest version.",
                "project": p.summary()})
        for L in layers:
            L.setdefault("id", uuid.uuid4().hex[:6])
            if L["type"] == "background":
                L.setdefault("mode", "remove")
        # only one background layer makes sense
        bgs = [L for L in layers if L["type"] == "background"]
        if len(bgs) > 1:
            keep = bgs[-1]["id"]
            layers = [L for L in layers if L["type"] != "background" or L["id"] == keep]
        p.state["layers"] = layers
        bump_layers(p, client)
        p.save_state()
    auto.sync(p, delay=0.3)  # an edit on an untracked selection: track it now
    return p.summary()


class Place(BaseModel):
    frame: int
    x: float
    y: float
    repin: bool = False  # dropped by hand: pin to whatever object is under the drop point


@app.post("/api/projects/{pid}/layers/{lid}/place")
def place_text(pid: str, lid: str, body: Place, client: str | None = None):
    """Move a text layer so its centre is at (x, y) on `frame`; anchored text keeps the offset."""
    p = proj(pid)
    with p.lock:
        L = next((L for L in p.state["layers"] if L["id"] == lid), None)
        if L is None:
            raise HTTPException(404)
        hit = None
        if body.repin:
            hit = p.object_at(body.frame, body.x, body.y)
            if hit:
                L["object"] = hit
                L.pop("pin", None)
        anchor = L.get("object")
        tr = p.tracks.get(anchor) if anchor else None
        if tr is not None and not np.isnan(tr["cx"][body.frame]):
            L["dx"] = body.x - float(tr["cx"][body.frame])
            L["dy"] = body.y - float(tr["cy"][body.frame])
            hh = tr["h"][body.frame]
            L["ref_h"] = None if np.isnan(hh) else float(hh)
            L["pin"] = {"frame": body.frame, "x": body.x, "y": body.y}
            L["x"], L["y"] = body.x, body.y  # screen spot, used when the text doesn't move
        else:
            L["object"] = None
            L["x"], L["y"] = body.x, body.y
        bump_layers(p, client)
        p.save_state()
    auto.sync(p, delay=0.3)
    return p.summary() | {"dropped_on": hit}


@app.post("/api/projects/{pid}/text")
def add_text(pid: str, body: Place, client: str | None = None):
    p = proj(pid)
    anchor = p.object_at(body.frame, body.x, body.y)
    with p.lock:
        L = {"id": uuid.uuid4().hex[:6], "type": "text", "text": "Text", "font": R.default_font(),
             "size": 0.08, "color": "#FFFFFF", "outline": "#000000", "outline_width": 0.0,
             "object": anchor, "follow_scale": True}
        p.state["layers"].append(L)
    return place_text(pid, L["id"], body, client) | {"new_layer": L["id"]}


@app.post("/api/projects/{pid}/assets")
async def upload_asset(pid: str, file: UploadFile = File(...)):
    p = proj(pid)
    (p.dir / "assets").mkdir(exist_ok=True)
    name = f"assets/{uuid.uuid4().hex[:8]}{Path(file.filename or 'x.png').suffix.lower()}"
    with (p.dir / name).open("wb") as f:
        shutil.copyfileobj(file.file, f)
    if cv2.imread(str(p.dir / name)) is None:
        (p.dir / name).unlink()
        raise HTTPException(400, "Not an image")
    return {"path": name}


# ---------------------------------------------------------------- export
@app.post("/api/projects/{pid}/export")
def export(pid: str, fmt: str = "mp4"):
    p = proj(pid)
    if fmt not in ("mp4", "mov"):
        raise HTTPException(400, "fmt must be mp4 or mov")

    def work(progress):
        W, H, fps = p.meta["width"], p.meta["height"], p.meta["fps"]
        layers = [dict(L) for L in p.state["layers"]]
        alpha_out = fmt == "mov"
        (p.dir / "exports").mkdir(exist_ok=True)
        out = p.dir / "exports" / f"{p.meta['name']}_edited.{fmt}"
        dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(p.source), "-fps_mode", "passthrough", "-f", "rawvideo",
                                "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        venc = (["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"] if alpha_out else
                ["-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt",
                                "rgba" if alpha_out else "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                                "-i", str(p.source), "-map", "0:v", "-map", "1:a?", *venc,
                                "-c:a", "aac", "-b:a", "192k", str(out)], stdin=subprocess.PIPE)
        size = W * H * 3
        i = 0
        try:
            while True:
                buf = dec.stdout.read(size)
                if len(buf) < size:
                    break
                img = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
                rgb, alpha = R.render(img, p, min(i, p.n - 1), layers)
                if alpha_out:
                    a = np.full((H, W), 255, np.uint8) if alpha is None else (alpha * 255).astype(np.uint8)
                    enc.stdin.write(np.dstack([rgb, a]).tobytes())
                else:
                    if alpha is not None:  # background removed but no alpha channel: use black
                        rgb = (rgb * alpha[..., None]).astype(np.uint8)
                    enc.stdin.write(rgb.tobytes())
                i += 1
                if i % 5 == 0:
                    progress(min(0.99, i / p.n), f"Rendering frame {i} of {p.n}")
        finally:
            enc.stdin.close()
            enc.wait()
            dec.wait()
        if enc.returncode != 0:
            raise RuntimeError("Encoding failed")
        return {"file": f"/api/projects/{pid}/exports/{out.name}", "name": out.name}

    return {"job": start_job("export", work, project=pid)}


@app.get("/api/projects/{pid}/exports/{name}")
def download(pid: str, name: str):
    p = proj(pid)
    f = (p.dir / "exports" / name).resolve()
    if f.parent != (p.dir / "exports").resolve() or not f.exists():
        raise HTTPException(404)
    return FileResponse(f, filename=name)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.on_event("startup")
def _warm():
    threading.Thread(target=T.warmup, daemon=True).start()  # the default model; others load on first use
