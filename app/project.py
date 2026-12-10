"""Project storage: source video, proxy frames, tracked masks and edit layers."""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import uuid
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "projects"
PROXY_LONG_SIDE = 960


def _even(x: float) -> int:
    return max(2, int(round(x / 2)) * 2)


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    info = json.loads(out)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])
    fps = float(Fraction(v.get("avg_frame_rate") or v["r_frame_rate"])) or 24.0
    w, h = int(v["width"]), int(v["height"])
    # respect rotation metadata (phone videos)
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    if abs(rot) in (90, 270):
        w, h = h, w
    return {"fps": fps, "width": w, "height": h, "has_audio": has_audio,
            "duration": float(info["format"].get("duration", 0))}


class MaskStore:
    """Binary masks for every frame, bit-packed to keep memory low."""

    def __init__(self, n: int, h: int, w: int):
        self.n, self.h, self.w = n, h, w
        self.bits = np.zeros((n, h, (w + 7) // 8), np.uint8)
        self.have = np.zeros(n, bool)

    def set(self, i: int, m: np.ndarray):
        self.bits[i] = np.packbits(m.astype(bool), axis=1)
        self.have[i] = True

    def get(self, i: int) -> np.ndarray | None:
        if i < 0 or i >= self.n or not self.have[i]:
            return None
        return np.unpackbits(self.bits[i], axis=1, count=self.w).astype(bool)

    def clear(self):
        self.bits[:] = 0
        self.have[:] = False

    def save(self, path: Path):
        np.savez_compressed(path, bits=self.bits, have=self.have)

    @classmethod
    def load(cls, path: Path, n: int, h: int, w: int) -> "MaskStore":
        s = cls(n, h, w)
        d = np.load(path)
        s.bits[:] = d["bits"]
        s.have[:] = d["have"]
        return s


def clean_mask(m: np.ndarray, keep_frac: float = 0.1) -> np.ndarray:
    """Drop disconnected blobs smaller than keep_frac of the biggest piece (tracking specks
    on nearby things), keeping real multi-part objects like a pair of shoes."""
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 2:
        return m
    areas = st[1:, cv2.CC_STAT_AREA]
    ok = np.nonzero(areas >= keep_frac * areas.max())[0] + 1
    return np.isin(lbl, ok)


class Project:
    def __init__(self, pid: str):
        self.id = pid
        self.dir = ROOT / pid
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.state = json.loads((self.dir / "state.json").read_text())
        self.lock = threading.RLock()
        self.masks: dict[str, MaskStore] = {}
        self.tracks: dict[str, dict] = {}
        for oid in self.state["objects"]:
            p = self.dir / "objects" / f"{oid}.npz"
            if p.exists():
                self.masks[oid] = MaskStore.load(p, self.n, self.ph, self.pw)
                self.compute_track(oid, use_cache=True)

    # ---- basic properties
    @property
    def n(self) -> int: return self.meta["frames"]
    @property
    def pw(self) -> int: return self.meta["proxy_width"]
    @property
    def ph(self) -> int: return self.meta["proxy_height"]
    @property
    def source(self) -> Path: return self.dir / self.meta["source"]

    def frame_path(self, i: int) -> Path:
        return self.dir / "frames" / f"{i:05d}.jpg"

    def proxy_frame(self, i: int) -> np.ndarray:
        img = cv2.imread(str(self.frame_path(i)), cv2.IMREAD_COLOR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # ---- persistence
    def save_state(self):
        with self.lock:
            self.state["version"] = self.state.get("version", 0) + 1
            tmp = self.dir / "state.json.tmp"
            tmp.write_text(json.dumps(self.state, indent=1))
            tmp.replace(self.dir / "state.json")

    def save_masks(self, oid: str):
        (self.dir / "objects").mkdir(exist_ok=True)
        self.masks[oid].save(self.dir / "objects" / f"{oid}.npz")

    # ---- objects
    def store(self, oid: str) -> MaskStore:
        if oid not in self.masks:
            self.masks[oid] = MaskStore(self.n, self.ph, self.pw)
        return self.masks[oid]

    def mask(self, oid: str, i: int) -> np.ndarray | None:
        """Object mask on frame i, without the stray specks SAM sometimes adds."""
        s = self.masks.get(oid)
        m = s.get(i) if s else None
        return None if m is None else clean_mask(m)

    def compute_track(self, oid: str, use_cache: bool = False):
        """Per-frame centroid / height of an object (normalised), smoothed, plus colour stats
        and the object's frame-to-frame motion (for pinning things to a spot on it)."""
        s = self.masks[oid]
        cx = np.full(self.n, np.nan); cy = np.full(self.n, np.nan); hh = np.full(self.n, np.nan)
        ys_all = np.arange(self.ph)[:, None]; xs_all = np.arange(self.pw)[None, :]
        for i in np.nonzero(s.have)[0]:
            m = s.get(i)
            area = m.sum()
            if area < 20:
                continue
            cx[i] = (m * xs_all).sum() / area / self.pw
            cy[i] = (m * ys_all).sum() / area / self.ph
            rows = np.nonzero(m.any(axis=1))[0]
            hh[i] = (rows[-1] - rows[0] + 1) / self.ph
        def smooth(a, k=5):
            out = a.copy()
            for i in range(len(a)):
                lo, hi = max(0, i - k // 2), min(len(a), i + k // 2 + 1)
                win = a[lo:hi]
                win = win[~np.isnan(win)]
                if not np.isnan(a[i]) and len(win):
                    out[i] = win.mean()
            return out
        # colour statistics (median LAB inside mask) from a sample of frames
        labs = []
        idx = np.nonzero(s.have)[0]
        for i in idx[:: max(1, len(idx) // 12)]:
            m = s.get(i)
            if m.sum() < 50:
                continue
            lab = cv2.cvtColor(self.proxy_frame(i), cv2.COLOR_RGB2LAB)
            labs.append(lab[m])
        if labs:
            px = np.concatenate(labs)
            med = np.median(px, axis=0).tolist()
        else:
            med = [128.0, 128.0, 128.0]
        self.tracks[oid] = {"cx": smooth(cx), "cy": smooth(cy), "h": smooth(hh), "lab": med,
                            "motion": self._motion(oid, cx, cy, use_cache)}

    MOTION_VERSION = 2

    def _motion(self, oid: str, cx, cy, use_cache: bool) -> np.ndarray:
        """(n, 3, 3) homographies A[i] (proxy pixels) such that a point p on the object at
        frame f lands at A[i] @ inv(A[f]) @ p on frame i. NaN where the object is absent.

        Built from feature points tracked on and right around the object (LK optical flow with
        a forward-backward check), fitted with a RANSAC homography per frame step. Following
        real texture keeps a pinned spot locked to the surface even when the object is partly
        out of frame or mostly textureless (water, sky, a plain wall), where it borrows the
        texture at the object's edges."""
        src = self.dir / "objects" / f"{oid}.npz"
        cache = self.dir / "objects" / f"{oid}.motion.npz"
        mtime = src.stat().st_mtime if src.exists() else 0.0
        if use_cache and cache.exists():
            c = np.load(cache)
            if (float(c["mtime"]) == mtime and int(c.get("ver", 1)) == self.MOTION_VERSION
                    and c["A"].shape == (self.n, 3, 3)):
                return c["A"]
        A = np.full((self.n, 3, 3), np.nan)
        present = [i for i in range(self.n) if not np.isnan(cx[i])]
        if not present:
            return A
        gray = lambda i: cv2.cvtColor(self.proxy_frame(i), cv2.COLOR_RGB2GRAY)
        near = max(5, int(0.01 * self.pw))
        wide = max(15, int(0.06 * self.pw))
        lk = dict(winSize=(21, 21), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

        def step_between(g0, g1, m0):
            pts = None
            for grow in (near, wide):  # the object itself first, then its surroundings
                region = cv2.dilate(m0.astype(np.uint8), np.ones((2 * grow + 1,) * 2, np.uint8))
                pts = cv2.goodFeaturesToTrack(g0, 1500, 0.01, 7, mask=region)
                if pts is not None and len(pts) >= 60:
                    break
            if pts is None or len(pts) < 12:
                return None
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts, None, **lk)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, nxt, None, **lk)
            ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm((back - pts)[:, 0], axis=1) < 1.0)
            p0, p1 = pts[ok], nxt[ok]
            if len(p0) < 12:
                return None
            Hs, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 1.5)
            if Hs is not None and inl.sum() >= 12:
                return Hs / Hs[2, 2]
            M, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=1.5)
            return None if M is None else np.vstack([M, [0, 0, 1]])

        cur = np.eye(3)
        prev, g_prev = None, None
        for i in present:
            g = gray(i)
            if prev is not None:
                step = step_between(g_prev, g, self.mask(oid, prev)) if i == prev + 1 else None
                if step is None:  # gap or failed fit: carry by centroid shift
                    step = np.array([[1, 0, (cx[i] - cx[prev]) * self.pw],
                                     [0, 1, (cy[i] - cy[prev]) * self.ph], [0, 0, 1]])
                cur = step @ cur
                cur = cur / cur[2, 2]
            A[i] = cur
            prev, g_prev = i, g
        if src.exists():
            np.savez(cache, A=A, mtime=mtime, ver=self.MOTION_VERSION)
        return A

    def object_at(self, i: int, x: float, y: float) -> str | None:
        """Object under (x, y) on frame i; tracked objects win over single-frame selections,
        then the newest one."""
        px, py = int(x * self.pw), int(y * self.ph)
        if not (0 <= py < self.ph and 0 <= px < self.pw):
            return None
        hits = [oid for oid in reversed(list(self.state["objects"]))
                if (m := self.mask(oid, i)) is not None and m[py, px]]
        tracked = [oid for oid in hits if self.state["objects"][oid].get("tracked")]
        return (tracked or hits or [None])[0]

    def summary(self) -> dict:
        objs = []
        for oid, o in self.state["objects"].items():
            s = self.masks.get(oid)
            cov = s.have.astype(np.uint8) if s is not None else np.zeros(self.n, np.uint8)
            # coverage string: 1 char per ~frame bucket (max 200)
            buckets = np.array_split(cov, min(200, self.n))
            objs.append({**o, "coverage": "".join("1" if b.any() else "0" for b in buckets)})
        return {"id": self.id, "meta": self.meta, "objects": objs,
                "layers": self.state["layers"], "version": self.state.get("version", 0),
                "layers_version": self.state.get("layers_version", 0),
                "model": self.state.get("model", "tiny")}


_projects: dict[str, Project] = {}
_plock = threading.Lock()


def get(pid: str) -> Project:
    with _plock:
        if pid not in _projects:
            if not (ROOT / pid / "meta.json").exists():
                raise KeyError(pid)
            _projects[pid] = Project(pid)
        return _projects[pid]


def list_projects() -> list[dict]:
    out = []
    if ROOT.exists():
        for d in sorted(ROOT.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if (d / "meta.json").exists():
                m = json.loads((d / "meta.json").read_text())
                out.append({"id": d.name, "name": m.get("name", d.name), "duration": m["duration"],
                            "thumb": f"/api/projects/{d.name}/frame/0?raw=1"})
    return out


def create(upload_path: Path, name: str) -> Project:
    pid = uuid.uuid4().hex[:10]
    d = ROOT / pid
    (d / "frames").mkdir(parents=True)
    src = d / ("source" + (upload_path.suffix.lower() or ".mp4"))
    shutil.move(str(upload_path), src)
    info = probe(src)
    scale = PROXY_LONG_SIDE / max(info["width"], info["height"])
    scale = min(1.0, scale)
    pw, ph = _even(info["width"] * scale), _even(info["height"] * scale)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(src), "-fps_mode", "passthrough", "-vf", f"scale={pw}:{ph}", "-q:v", "3",
         "-start_number", "0", str(d / "frames" / "%05d.jpg")],
        check=True,
    )
    frames = len(list((d / "frames").glob("*.jpg")))
    meta = {**info, "name": name, "source": src.name, "frames": frames,
            "proxy_width": pw, "proxy_height": ph}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    (d / "state.json").write_text(json.dumps({"objects": {}, "layers": [], "version": 0}))
    return get(pid)


def delete(pid: str):
    with _plock:
        _projects.pop(pid, None)
    shutil.rmtree(ROOT / pid, ignore_errors=True)
