"""Report images drawn from replay.json (). Always available (matplotlib, no browser needed):
- top-down diagram: road photo (the job's own ground_texture.png), both paths, bodies at the middle of the impact
  window, contact marker, scale bar; same orientation as the viewer's Top preset (+x right, +y down the screen);
- key frames: three top-down panels at fixed offsets around the impact;
- video frame: the user's own frame nearest the impact time, with the named tracked boxes.
Positions are the replay's tracked road points (centre placement); bodies use the replay display size."""
from __future__ import annotations

import math
import pathlib
from typing import Any

import numpy as np

from inertis.report.common import report_cfg


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#24242A"})
    return plt


def _pose(v: dict[str, Any], t: float) -> tuple[float, float, float] | None:
    """Interpolated (x, y, heading rad) at t; heading from the path direction over +-0.25 s (display only)."""
    P = sorted(v.get("points") or [], key=lambda p: p["t"])
    if not P or t < P[0]["t"] or t > P[-1]["t"]:
        return None
    ts = np.array([p["t"] for p in P])
    xs = np.array([p["x_m"] for p in P])
    ys = np.array([p["y_m"] for p in P])
    x, y = float(np.interp(t, ts, xs)), float(np.interp(t, ts, ys))
    a, b = max(ts[0], t - 0.25), min(ts[-1], t + 0.25)
    dx = float(np.interp(b, ts, xs) - np.interp(a, ts, xs))
    dy = float(np.interp(b, ts, ys) - np.interp(a, ts, ys))
    if math.hypot(dx, dy) < 0.05:          # nearly stopped: direction over the whole track
        dx, dy = xs[-1] - xs[0], ys[-1] - ys[0]
    return x, y, math.atan2(dy, dx)


def _pose_near(v: dict[str, Any], t: float, max_dt: float = 1.5) -> tuple[tuple[float, float, float] | None, float]:
    """Pose at t; if the track does not cover t, the nearest tracked pose within max_dt (returned dt != 0)."""
    p = _pose(v, t)
    if p is not None:
        return p, 0.0
    P = sorted(v.get("points") or [], key=lambda q: q["t"])
    if not P:
        return None, 0.0
    tn = P[0]["t"] if t < P[0]["t"] else P[-1]["t"]
    return (_pose(v, tn), tn - t) if abs(tn - t) <= max_dt else (None, 0.0)


EXTRAP = "#121214"


def _ext(motion: dict[str, Any] | None, tid: int) -> dict[str, Any] | None:
    e = ((motion or {}).get("vehicles") or {}).get(str(tid))
    return e if e and e.get("extrapolated") and e.get("abs") else None


def _ext_pose(e: dict[str, Any], t: float) -> tuple[float, float, float] | None:
    A = e["abs"]
    if t < A[0][0]:
        return None
    if t >= A[-1][0]:
        return A[-1][1], A[-1][2], A[-1][3]             # stopped: final extrapolated pose
    ts = [a[0] for a in A]
    i = int(np.searchsorted(ts, t, side="right")) - 1
    u = (t - A[i][0]) / (A[i + 1][0] - A[i][0]) if A[i + 1][0] > A[i][0] else 0.0
    return tuple(A[i][k] + u * (A[i + 1][k] - A[i][k]) for k in (1, 2, 3))


def _place(ax, v, n, t, motion=None):
    """Body at t. Past the end of the track: the extrapolated pose (dashed outline) when the vehicle was continued,
    else the nearest tracked pose within 1.5 s, faded with a dashed edge (label *)."""
    e = _ext(motion, n["track_id"])
    if e is not None and _pose(v, t) is None and t > e["abs"][0][0]:
        q = _ext_pose(e, t)
        if q is not None:
            _body(ax, q, n.get("display_dims_m") or {}, n["identity_colour"], n["letter"], alpha=0.55, dashed=True)
            return "extrapolated"
    p, dt = _pose_near(v, t)
    if p is None:
        return None
    if dt == 0.0:
        _body(ax, p, n.get("display_dims_m") or {}, n["identity_colour"], n["letter"])
    else:
        _body(ax, p, n.get("display_dims_m") or {}, n["identity_colour"], n["letter"] + "*", alpha=0.4, dashed=True)
    return dt


def _body(ax, pose, dims, colour, label=None, alpha=0.9, dashed=False):
    from matplotlib.patches import Polygon
    x, y, h = pose
    L, W = float(dims.get("L", 4.5)), float(dims.get("W", 1.8))
    c, s = math.cos(h), math.sin(h)
    pts = [(x + a * c - b * s, y + a * s + b * c) for a, b in ((L / 2, W / 2), (L / 2, -W / 2), (-L / 2, -W / 2), (-L / 2, W / 2))]
    ax.add_patch(Polygon(pts, closed=True, facecolor=colour, edgecolor="#0f172a", lw=1.0, alpha=alpha, zorder=5,
                         ls="--" if dashed else "-"))
    ax.plot([x, x + 0.45 * L * c], [y, y + 0.45 * L * s], color="#0f172a", lw=1.0, zorder=6)   # heading tick
    if label:
        ax.text(x, y, label, ha="center", va="center", fontsize=9, fontweight="bold", color="white", zorder=7)


def _background(ax, replay: dict[str, Any], texture: pathlib.Path | None) -> None:
    gt = (replay.get("scene") or {}).get("ground_texture")
    if gt and texture is not None and texture.is_file():
        from PIL import Image
        im = np.asarray(Image.open(texture).convert("RGBA")).copy()
        black = im[..., :3].astype(int).sum(axis=2) <= 6          # outside the warped photo
        im[black, 3] = 0
        x0, y0, x1, y1 = gt["extent_xy_m"]
        ax.imshow(im, extent=(x0, x1, y1, y0), origin="upper", zorder=0, interpolation="bilinear")


def _frame_axes(ax, replay: dict[str, Any], names: list[dict[str, Any]], pad: float = 6.0, motion=None) -> None:
    ids = {n["track_id"] for n in names if n["role"] == "collision"}
    pts = [(p["x_m"], p["y_m"]) for v in replay.get("vehicles") or [] if v["id"] in ids for p in v["points"]]
    for i in ids:
        e = _ext(motion, i)
        if e:
            pts += [(a[1], a[2]) for a in e["abs"]] + [tuple(q) for q in e["fan_xy"]]
    reg = (replay.get("contact_window") or {}).get("region")
    if reg:
        pts.append(tuple(reg["road_xy_m"]))
    a = np.asarray(pts) if pts else np.zeros((1, 2))
    lo, hi = a.min(axis=0) - pad, a.max(axis=0) + pad
    span = max(hi - lo) / 2
    c = (lo + hi) / 2
    ax.set_xlim(c[0] - span, c[0] + span)
    ax.set_ylim(c[1] + span, c[1] - span)       # +y down the screen, as the viewer's Top preset
    ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_facecolor("#ECEAE5")
    # scale bar: a round length near 1/5 of the view
    target = 2 * span / 5
    bar = min((1, 2, 5, 10, 20, 50, 100), key=lambda b: abs(b - target))
    x0, y0 = c[0] - span * 0.92, c[1] + span * 0.9
    ax.plot([x0, x0 + bar], [y0, y0], color="#0f172a", lw=3, solid_capstyle="butt", zorder=8)
    ax.text(x0 + bar / 2, y0 - span * 0.04, f"{bar} m", ha="center", va="bottom", fontsize=8, color="#0f172a", zorder=8)


def _paths(ax, replay, names, t_end=None, motion=None):
    col = {n["track_id"]: n["identity_colour"] for n in names if n["role"] == "collision"}
    for tid, c in col.items():
        e = _ext(motion, tid)
        if e is None:
            continue
        A = [a for a in e["abs"] if t_end is None or a[0] <= t_end]
        if len(A) > 1:
            ax.plot([a[1] for a in A], [a[2] for a in A], color=c, lw=2.0, ls=(0, (4, 3)), alpha=0.95, zorder=3)
        if t_end is None or t_end >= e["end_t"]:
            from matplotlib.patches import Polygon
            ax.add_patch(Polygon(e["fan_xy"], closed=True, facecolor=c, edgecolor=c, alpha=0.18, lw=0.8, zorder=2))
    for v in replay.get("vehicles") or []:
        if v["id"] not in col:
            continue
        P = sorted(v["points"], key=lambda p: p["t"])
        if t_end is not None:
            P = [p for p in P if p["t"] <= t_end]
        if len(P) > 1:
            ax.plot([p["x_m"] for p in P], [p["y_m"] for p in P], color=col[v["id"]], lw=2.0, alpha=0.9, zorder=3)


def _contact(ax, replay):
    reg = (replay.get("contact_window") or {}).get("region")
    if not reg:
        return
    from matplotlib.patches import Circle
    x, y = reg["road_xy_m"]
    r = max(0.8, min(float(reg.get("radius_m") or 2.0), 15.0))
    ax.add_patch(Circle((x, y), r, fill=False, ls="--", lw=1.4, ec="#dc2626", zorder=6))
    ax.plot([x], [y], marker="x", color="#dc2626", ms=9, mew=2, zorder=9)


def t_mid(replay: dict[str, Any]) -> float | None:
    w = replay.get("impact_time_range_s") or (replay.get("contact_window") or {}).get("t_range_s")
    return None if not w else (float(w[0]) + float(w[1])) / 2


def top_down(replay: dict[str, Any], identity: dict[str, Any], texture: pathlib.Path | None, out: pathlib.Path,
             motion: dict[str, Any] | None = None) -> pathlib.Path:
    plt = _mpl()
    names = identity["vehicles"]
    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=150)
    _background(ax, replay, texture)
    _frame_axes(ax, replay, names, motion=motion)
    _paths(ax, replay, names, motion=motion)
    _contact(ax, replay)
    tm = t_mid(replay)
    by_id = {v["id"]: v for v in replay.get("vehicles") or []}
    starred = []
    for n in names:
        if n["role"] != "collision" or tm is None:
            continue
        dt = _place(ax, by_id[n["track_id"]], n, tm, motion)
        if dt == "extrapolated":
            continue
        if dt:
            starred.append(f"{n['letter']}*: not tracked at this time; last tracked position shown ({dt:+.2f} s)")
    handles = [plt.Line2D([], [], color=n["identity_colour"], lw=3, label=n["name"]) for n in names if n["role"] == "collision"]
    handles.append(plt.Line2D([], [], color="#dc2626", marker="x", ls="--", label="Point of contact (estimated area)"))
    if any(_ext(motion, n["track_id"]) for n in names if n["role"] == "collision"):
        handles.append(plt.Line2D([], [], color=EXTRAP, lw=2, ls=(0, (4, 3)),
                                  label="dashed: " + (motion or {}).get("label", "extrapolated, not measured")))
        from matplotlib.patches import Patch
        handles.append(Patch(facecolor="#9A9AA2", alpha=0.35, label="range of stopping positions (extrapolated)"))
    for txt in starred:
        handles.append(plt.Line2D([], [], color="#64748b", ls="--", label=txt))
    ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.92)
    ax.set_title("Top-down diagram: paths and positions at the impact time", fontsize=10, loc="left")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def keyframes(replay: dict[str, Any], identity: dict[str, Any], texture: pathlib.Path | None, out: pathlib.Path,
              motion: dict[str, Any] | None = None) -> pathlib.Path | None:
    tm = t_mid(replay)
    if tm is None:
        return None
    plt = _mpl()
    names = identity["vehicles"]
    offs = report_cfg()["report"]["keyframe_offsets_s"]
    fig, axs = plt.subplots(1, len(offs), figsize=(10.5, 3.9), dpi=150)
    by_id = {v["id"]: v for v in replay.get("vehicles") or []}
    for ax, o in zip(np.atleast_1d(axs), offs):
        t = tm + float(o)
        _background(ax, replay, texture)
        _frame_axes(ax, replay, names, motion=motion)
        _paths(ax, replay, names, t_end=t, motion=motion)
        if abs(o) < 1e-9:
            _contact(ax, replay)
        for n in names:
            if n["role"] == "collision":
                _place(ax, by_id[n["track_id"]], n, t, motion)
        lab = "impact (middle of the window)" if abs(o) < 1e-9 else f"{o:+.1f} s from impact"
        ax.set_title(f"t = {t:.2f} s  ({lab})", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def video_frame(video: pathlib.Path, tracks_doc: dict[str, Any] | None, identity: dict[str, Any], t: float,
                out: pathlib.Path) -> pathlib.Path | None:
    """The user's own frame nearest t, with the named boxes of the collision vehicles (drawn only where tracked)."""
    import cv2
    if not video.is_file() or not tracks_doc:
        return None
    recs = tracks_doc.get("records") or []
    if not recs:
        return None
    fi = min(recs, key=lambda r: abs(float(r["t"]) - t))["frame"]
    cap = cv2.VideoCapture(str(video))
    i, fr = 0, None
    while cap.grab():
        if i == fi:
            ok, fr = cap.retrieve()
            break
        i += 1
    cap.release()
    if fr is None:
        return None
    lw = max(2, int(round(fr.shape[0] / 300)))
    for n in identity["vehicles"]:
        if n["role"] != "collision":
            continue
        r = next((r for r in recs if r["frame"] == fi and r["track_id"] == n["track_id"]), None)
        if not r:
            continue
        h = n["identity_colour"].lstrip("#")
        bgr = (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))
        x0, y0, x1, y1 = (int(round(v)) for v in r["box_xyxy"])
        cv2.rectangle(fr, (x0, y0), (x1, y1), bgr, lw)
        txt = n["name"]
        sc = max(0.45, fr.shape[0] / 1100)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, sc, 1)
        cv2.rectangle(fr, (x0, max(0, y0 - th - 8)), (x0 + tw + 8, y0), bgr, -1)
        cv2.putText(fr, txt, (x0 + 4, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, sc, (255, 255, 255), 1, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), fr)
    return out
