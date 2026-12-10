"""Applies edit layers (background, recolor, text) to a frame at any resolution."""
from __future__ import annotations

import functools
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIRS = [Path("/System/Library/Fonts"), Path("/Library/Fonts"), Path.home() / "Library/Fonts",
             Path("/System/Library/Fonts/Supplemental")]


@functools.lru_cache(maxsize=1)
def list_fonts() -> list[dict]:
    seen, out = set(), []
    for d in FONT_DIRS:
        if not d.exists():
            continue
        for p in sorted(d.glob("*")):
            if p.suffix.lower() not in (".ttf", ".otf", ".ttc"):
                continue
            try:
                fam, style = ImageFont.truetype(str(p), 20).getname()
            except Exception:
                continue
            name = f"{fam} {style}".replace(" Regular", "").strip()
            if name in seen or fam.startswith("."):
                continue
            seen.add(name)
            out.append({"name": name, "path": str(p)})
    out.sort(key=lambda f: f["name"].lower())
    return out


def default_font() -> str:
    for want in ("Helvetica Neue Bold", "Arial Bold", "Helvetica Bold"):
        for f in list_fonts():
            if f["name"] == want:
                return f["path"]
    return list_fonts()[0]["path"] if list_fonts() else ""


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def hex_lab(h: str) -> np.ndarray:
    px = np.array([[hex_rgb(h)]], np.uint8)
    return cv2.cvtColor(px, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)


def _guided(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Colour guided filter (He et al. 2010): smooths p but lets its edges follow the edges
    in image I (float HxWx3 in 0..1)."""
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)
    mI = np.stack([box(I[..., c]) for c in range(3)], -1)
    mp = box(p)
    cov = np.stack([box(I[..., c] * p) for c in range(3)], -1) - mI * mp[..., None]
    var = np.empty(I.shape[:2] + (3, 3), np.float32)
    for a in range(3):
        for b in range(a, 3):
            v = box(I[..., a] * I[..., b]) - mI[..., a] * mI[..., b]
            var[..., a, b] = v
            var[..., b, a] = v
    var += eps * np.eye(3, dtype=np.float32)
    A = np.linalg.solve(var, cov[..., None])[..., 0]
    b = mp - (A * mI).sum(-1)
    return (np.stack([box(A[..., c]) for c in range(3)], -1) * I).sum(-1) + box(b)


def snap_edges(guide: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Pull a coarse (upscaled) mask's edge onto the real edges of the full-resolution frame."""
    H, W = m.shape
    r = max(2, int(0.008 * min(H, W)))
    ys, xs = np.nonzero(m > 0.02)
    pad = 4 * r
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
    I = np.clip(guide[y0:y1, x0:x1], 0, 255).astype(np.float32) / 255
    q = _guided(I, m[y0:y1, x0:x1], r, 1e-3)
    out = np.zeros_like(m)
    out[y0:y1, x0:x1] = np.clip((q - 0.5) * 1.6 + 0.5, 0, 1)
    return out


def colour_reach(guide: np.ndarray, m: np.ndarray, reach: float, tol: float = 3.0) -> np.ndarray:
    """Also take nearby pixels that have the object's own colour, e.g. a shirt showing between
    strands of hair, which the selection model can't separate.

    Colour = LAB of the object's typical core pixels (the 80% closest to its
    median, so shadows and stray pixels don't widen it); a pixel within `tol` standard
    deviations, and within `reach` x the frame's short side of the selection, is added with a
    soft falloff. If matching colour covers a big part of the surroundings (a white shirt by a
    white wall), it isn't a detail the mask missed, so nothing is added on that frame.
    Measured on the basketball shirt (5 frames): unrecoloured shirt red next to the braids
    15-20% -> 8-12%; 1-40 px added on the neighbouring ball (chroma alone added 450-620)."""
    H, W = m.shape
    s = min(H, W)
    r = max(2, int(reach * s))
    hard = (m > 0.5).astype(np.uint8)
    ys, xs = np.nonzero(hard)
    if len(xs) < 50:
        return m
    y0, y1 = max(0, ys.min() - r), min(H, ys.max() + r + 1)
    x0, x1 = max(0, xs.min() - r), min(W, xs.max() + r + 1)
    hc = hard[y0:y1, x0:x1]
    # full LAB: brightness as well as hue, so a shaded red-brown ball isn't taken for a red shirt
    ab = cv2.cvtColor(np.clip(guide[y0:y1, x0:x1], 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    ker = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    core = cv2.erode(hc, ker(max(1, int(0.01 * s)))) > 0
    if core.sum() < 50:
        return m
    c = ab[core]
    med = np.median(c, 0)
    dist = np.linalg.norm(c - med, axis=1)
    c = c[dist <= np.percentile(dist, 80)]
    mu = c.mean(0)
    ic = np.linalg.inv(np.cov(c.T) + np.eye(3) * 2)
    zone = (cv2.dilate(hc, ker(r)) > 0) & (hc == 0)
    # only fill in *inside the object's outline* (its convex hull): gaps between strands of
    # hair lie inside a shirt's outline; a neighbouring ball of a similar colour does not
    # (outline of the main body only, so a stray piece can't stretch it over a neighbour)
    cnts, _ = cv2.findContours(hc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros_like(hc)
    cv2.fillPoly(hull, [cv2.convexHull(max(cnts, key=cv2.contourArea))], 1)
    zone &= hull > 0
    if not zone.any():
        return m
    d = ab[zone] - mu
    md = np.sqrt(np.einsum("ni,ij,nj->n", d, ic, d))
    add = np.clip(tol + 1 - md, 0, 1)
    if add.sum() > 0.25 * zone.sum():
        return m
    out = m.copy()
    sub = out[y0:y1, x0:x1]
    sub[zone] = np.maximum(sub[zone], add)
    return out


def soft_mask(project, oid: str, i: int, W: int, H: int, guide: np.ndarray | None = None,
              feather: float = 1.2) -> np.ndarray | None:
    """Object mask at output size as 0..1. With a guide image the edge is snapped to it."""
    m = project.mask(oid, i)
    if m is None or not m.any():
        return None
    f = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    if guide is not None:
        return snap_edges(guide, f)
    sigma = feather * W / project.pw
    if sigma > 0.3:
        f = cv2.GaussianBlur(f, (0, 0), sigma)
    return np.clip(f, 0, 1)


@functools.lru_cache(maxsize=8)
def _bg_image(path: str, W: int, H: int) -> np.ndarray:
    img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    s = max(W / w, H / h)
    img = cv2.resize(img, (int(np.ceil(w * s)), int(np.ceil(h * s))), interpolation=cv2.INTER_AREA)
    y0, x0 = (img.shape[0] - H) // 2, (img.shape[1] - W) // 2
    return img[y0:y0 + H, x0:x0 + W].astype(np.float32)


def apply_background(img, layer, project, i, guide=None):
    """Returns (rgb float32, alpha or None)."""
    H, W = img.shape[:2]
    m = soft_mask(project, layer["object"], i, W, H, img if guide is None else guide)
    if m is None:
        m = np.zeros((H, W), np.float32)
    mode = layer.get("mode", "remove")
    if mode == "remove":
        return img, m
    if mode == "color":
        bg = np.empty_like(img); bg[:] = hex_rgb(layer.get("color", "#00B140"))
    elif mode == "blur":
        bg = cv2.GaussianBlur(img, (0, 0), max(1.0, layer.get("amount", 0.02) * W))
    elif mode == "image" and layer.get("image"):
        bg = _bg_image(str(project.dir / layer["image"]), W, H)
    else:
        return img, None
    m3 = m[..., None]
    return img * m3 + bg * (1 - m3), None


def apply_recolor(img, layer, project, i, guide=None):
    H, W = img.shape[:2]
    g = img if guide is None else guide
    m = soft_mask(project, layer["object"], i, W, H, g)
    if m is None:
        return img
    reach = layer.get("reach", 0.05)
    if reach > 0:
        m = colour_reach(g, m, reach)
    ys, xs = np.nonzero(m > 0.01)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = np.clip(img[y0:y1, x0:x1], 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    tL, ta, tb = hex_lab(layer.get("color", "#F5B700"))
    mL, ma, mb = project.tracks.get(layer["object"], {}).get("lab", [128, 128, 128])
    shade = layer.get("shading", 1.0)
    out = np.empty_like(lab)
    # keep the object's own light/shadow pattern, move its average to the target colour
    out[..., 0] = tL + (lab[..., 0] - mL) * shade
    out[..., 1] = ta + (lab[..., 1] - ma) * 0.25
    out[..., 2] = tb + (lab[..., 2] - mb) * 0.25
    rec = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
    a = (m[y0:y1, x0:x1] * layer.get("strength", 1.0))[..., None]
    img = img.copy()
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + rec * a
    return img


@functools.lru_cache(maxsize=64)
def _text_patch(text, font, px, color, outline, outline_px):
    try:
        f = ImageFont.truetype(font, px)
    except Exception:
        f = ImageFont.truetype(default_font(), px)
    pad = outline_px + 2
    dummy = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    bb = dummy.multiline_textbbox((0, 0), text, font=f, stroke_width=outline_px, align="center")
    w, h = bb[2] - bb[0] + 2 * pad, bb[3] - bb[1] + 2 * pad
    im = Image.new("RGBA", (max(1, w), max(1, h)), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.multiline_text((pad - bb[0], pad - bb[1]), text, font=f, fill=hex_rgb(color) + (255,),
                     stroke_width=outline_px, stroke_fill=hex_rgb(outline) + (255,), align="center")
    return np.asarray(im).astype(np.float32)


def pin_transform(project, oid: str, f: int, i: int):
    """3x3 homography from proxy pixels on frame f to proxy pixels on frame i, following the
    object's surface. None if the object is absent on either frame."""
    A = project.tracks.get(oid, {}).get("motion")
    if A is None or np.isnan(A[i, 0, 0]) or np.isnan(A[f, 0, 0]):
        return None
    return A[i] @ np.linalg.inv(A[f])


def _project(T, px, py):
    """Apply homography T at (px, py): the new point and the local 2x2 Jacobian."""
    v = T @ np.array([px, py, 1.0])
    w = v[2]
    h = v[:2] / w
    J = (T[:2, :2] - np.outer(h, T[2, :2])) / w
    return h, J


def text_geometry(layer, project, i, W, H):
    """Centre (px), scale and angle (degrees, counter-clockwise) for a text layer on frame i,
    or None if hidden."""
    anchor = layer.get("object")
    scale, angle = 1.0, 0.0
    if anchor and anchor in project.tracks:
        pin = layer.get("pin")
        if pin is None:  # older layers / re-pinned from the panel: offset from the centre on the selection frame
            tr = project.tracks[anchor]
            f = project.state["objects"].get(anchor, {}).get("frame")
            if f is not None and not np.isnan(tr["cx"][f]):
                pin = {"frame": f, "x": float(tr["cx"][f]) + layer.get("dx", 0),
                       "y": float(tr["cy"][f]) + layer.get("dy", 0)}
        T = pin_transform(project, anchor, pin["frame"], i) if pin else None
        if T is not None:
            # stuck to the spot it was placed on, moving with the surface
            (qx, qy), J = _project(T, pin["x"] * project.pw, pin["y"] * project.ph)
            x, y = qx / project.pw, qy / project.ph
            if layer.get("follow_scale"):
                scale = float(np.sqrt(abs(np.linalg.det(J))))
                angle = float(np.degrees(np.arctan2(-J[1, 0], J[0, 0])))
        else:
            tr = project.tracks[anchor]
            cx, cy, hh = tr["cx"][i], tr["cy"][i], tr["h"][i]
            if np.isnan(cx):
                return None
            x, y = cx + layer.get("dx", 0), cy + layer.get("dy", 0)
            if layer.get("follow_scale") and layer.get("ref_h") and not np.isnan(hh):
                scale = float(hh / layer["ref_h"])
    else:
        x, y = layer.get("x", 0.5), layer.get("y", 0.5)
    return x * W, y * H, scale, angle


def _rotate_patch(patch: np.ndarray, angle: float) -> np.ndarray:
    """Rotate an RGBA patch about its centre, growing the canvas to fit."""
    if abs(angle) < 0.2:
        return patch
    h, w = patch.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(np.ceil(w * c + h * s)), int(np.ceil(w * s + h * c))
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(patch, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))


def text_patch_for(layer, project, i, W, H):
    g = text_geometry(layer, project, i, W, H)
    if g is None:
        return None
    x, y, scale, angle = g
    px = max(4, int(round(layer.get("size", 0.08) * H * scale)))
    opx = int(round(layer.get("outline_width", 0) * px))
    patch = _text_patch(layer.get("text", "Text"), layer.get("font") or default_font(), px,
                        layer.get("color", "#FFFFFF"), layer.get("outline", "#000000"), opx)
    return _rotate_patch(patch, angle), x, y


def apply_text(img, layer, project, i):
    H, W = img.shape[:2]
    r = text_patch_for(layer, project, i, W, H)
    if r is None:
        return img
    patch, x, y = r
    ph, pw = patch.shape[:2]
    x0, y0 = int(round(x - pw / 2)), int(round(y - ph / 2))
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(W, x0 + pw), min(H, y0 + ph)
    if dx1 <= dx0 or dy1 <= dy0:
        return img
    p = patch[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
    a = p[..., 3:4] / 255.0 * layer.get("opacity", 1.0)
    img = img.copy()
    img[dy0:dy1, dx0:dx1] = img[dy0:dy1, dx0:dx1] * (1 - a) + p[..., :3] * a
    return img


def text_bbox(layer, project, i):
    """Normalised bbox of a text layer at frame i (for the editor overlay)."""
    W, H = project.pw, project.ph
    r = text_patch_for(layer, project, i, W, H)
    if r is None:
        return None
    patch, x, y = r
    ph, pw = patch.shape[:2]
    return [(x - pw / 2) / W, (y - ph / 2) / H, (x + pw / 2) / W, (y + ph / 2) / H]


def render(img: np.ndarray, project, i: int, layers: list[dict]):
    """img: HxWx3 uint8 RGB. Returns (rgb uint8, alpha float32 HxW or None)."""
    out = img.astype(np.float32)
    alpha = None
    for L in layers:
        if L.get("hidden"):
            continue
        if L["type"] == "background":
            out, alpha = apply_background(out, L, project, i, guide=img)
    for L in layers:
        if not L.get("hidden") and L["type"] == "recolor":
            out = apply_recolor(out, L, project, i, guide=img)
    for L in layers:
        if not L.get("hidden") and L["type"] == "text":
            before = out
            out = apply_text(out, L, project, i)
            if alpha is not None and out is not before:
                # text stays visible on transparent exports
                r = text_patch_for(L, project, i, img.shape[1], img.shape[0])
                if r:
                    patch, x, y = r
                    ta = np.zeros_like(alpha)
                    ph, pw = patch.shape[:2]
                    x0, y0 = int(round(x - pw / 2)), int(round(y - ph / 2))
                    sx0, sy0, dx0, dy0 = max(0, -x0), max(0, -y0), max(0, x0), max(0, y0)
                    dx1, dy1 = min(ta.shape[1], x0 + pw), min(ta.shape[0], y0 + ph)
                    if dx1 > dx0 and dy1 > dy0:
                        ta[dy0:dy1, dx0:dx1] = patch[sy0:sy0 + dy1 - dy0, sx0:sx0 + dx1 - dx0, 3] / 255.0
                    alpha = np.maximum(alpha, ta)
    return np.clip(out, 0, 255).astype(np.uint8), alpha


def checkerboard(H, W, cell=12):
    y, x = np.mgrid[0:H, 0:W]
    c = ((x // cell + y // cell) % 2).astype(np.float32)
    v = 0.78 + 0.12 * c
    return np.repeat((v * 255)[..., None], 3, axis=2)
