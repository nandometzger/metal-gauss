"""Compose the side-by-side timelapse into a GIF for the README.

The interactive page (build_timelapse_page.py) is the better artefact, but
GitHub cannot embed it, so a repo landing page with no moving picture shows
nothing of the one claim that is hard to convey in a table. This renders the
same frames, the same "most recent checkpoint at time t" rule, and the same
DONE stamps into a loop that GitHub will play inline.

Kept deliberately small: the repo's history was slimmed to a few MB, so a
40 MB GIF would be a poor trade for a landing-page visual. Target is <5 MB.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "bench" / "results" / "timelapse_frames.json"
# metal-gauss first: it is the subject, and readers scan left-to-right.
# Each trainer keeps one colour across the GIF, the page and the charts:
# slots 1-5 of the validated categorical palette, dark steps, in slot order,
# so every pair of neighbouring lanes passes the colour-vision checks
# (worst adjacent CVD delta E 11.1). Names are on every lane, so colour never
# identifies one alone. LichtFeld is a dev-branch build and says so.
LANES = [("metal-gauss", "metal-gauss"), ("spirula", "spirula-studio"),
         ("lichtfeld", "LichtFeld (dev)"), ("msplat", "msplat"), ("brush", "Brush")]
COL = {"metal-gauss": (51, 140, 237), "spirula": (231, 102, 36),
       "lichtfeld": (0, 168, 136), "msplat": (210, 142, 5), "brush": (226, 77, 139)}
# Every lane is a ladder of separate runs (collect_timelapse.py), so a frame is
# what that trainer gives you if you stop training at the time on the clock.
SUBTITLE = ("lego  ·  {view}  ·  PSNR/SSIM over 20 held-out views @800px  ·  "
            "every frame is a finished run of that length")
BG, PANEL, INK, DIM = (17, 20, 25), (24, 28, 34), (233, 230, 223), (137, 144, 155)
# Smaller UI inks: the DONE box, its sub-line, and the empty-panel placeholder.
STAMP_BG, STAMP_SUB, EMPTY, EMPTY_INK = (15, 18, 22), (185, 191, 200), (11, 14, 18), (90, 97, 107)


def palette_swatch(w: int, h: int) -> Image.Image:
    """Stripes of every colour the UI draws, to seed the GIF's shared palette.

    The palette is built from pixel counts, and the lane colours cover a few
    hundred pixels a frame against the panels' tens of thousands: without this
    the quantiser gave LichtFeld's teal bar to grey and Brush's magenta to red.
    """
    cols = list(COL.values()) + [BG, PANEL, INK, DIM, STAMP_BG, STAMP_SUB, EMPTY, EMPTY_INK]
    im = Image.new("RGB", (w, h))
    for k, c in enumerate(cols):
        im.paste(c, (k * w // len(cols), 0, (k + 1) * w // len(cols), h))
    return im


def lane_colour_errors(im: Image.Image, panel: int, pad: int, tol: int = 10) -> list:
    """(lane, colour found) for every lane whose header bar is not its colour."""
    bad = []
    for j, (key, _) in enumerate(LANES):
        got = im.convert("RGB").getpixel((pad + j * (panel + pad) + panel // 2, 63))
        if max(abs(a - b) for a, b in zip(got, COL[key])) > tol:
            bad.append((key, got))
    return bad


def fmt_splats(n: int) -> str:
    """A splat count short enough for a third of a panel: 5.0M, 312k, 9,876."""
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 10_000:
        return f"{n / 1e3:.0f}k"
    return f"{n:,}"


def timeline(frames: int, hold: int, t_end: float) -> list[tuple[float, float]]:
    """(training time shown, orbit position in [0, 1)) for every GIF frame.

    Time runs to t_end over `frames` frames and then holds for `hold` more,
    while the camera keeps moving, so the finished models are seen turning.
    """
    n = frames + hold
    return [(min(i, frames - 1) / (frames - 1) * t_end, i / n) for i in range(n)]


def current(frames: list[dict], t: float) -> dict | None:
    """The latest checkpoint a lane had written by time t (frames sorted by t)."""
    cur = None
    for f in frames:
        if f["t"] <= t:
            cur = f
    return cur


def _font(size, bold=False):
    """Prefer a real face; fall back loudly rather than silently to a bitmap."""
    for name in (("HelveticaNeue.ttc",) if not bold else
                 ("HelveticaNeue.ttc",)):
        for base in ("/System/Library/Fonts/", "/Library/Fonts/"):
            p = Path(base) / name
            if p.exists():
                try:
                    return ImageFont.truetype(str(p), size,
                                              index=1 if bold else 0)
                except OSError:
                    pass
    print(f"    [warn] no TrueType face found, falling back to bitmap at {size}px")
    return ImageFont.load_default()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "assets" / "timelapse.gif"))
    # 5 lanes at 168px make a 912px-wide GIF. With the orbit every panel
    # changes every frame, so size scales with panels x frames: 180px and 110
    # frames came to 6.4 MB, over the 5 MB target; 168px and 90 frames to 4.9.
    ap.add_argument("--panel", type=int, default=168)
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--hold", type=float, default=2.0,
                    help="seconds to hold the finished state before looping")
    ap.add_argument("--orbit", default=None,
                    help="directory from render_timelapse_orbit.py: panels follow "
                         "its orbiting camera instead of the one held-out view")
    a = ap.parse_args()
    orbit = json.loads((Path(a.orbit) / "index.json").read_text()) if a.orbit else None
    if orbit and (orbit["frames"], orbit["hold"]) != (a.frames, int(a.hold * a.fps)):
        raise SystemExit(f"--orbit was rendered for {orbit['frames']}+{orbit['hold']} "
                         f"frames; pass the same --frames, --fps and --hold")

    data = json.loads(SRC.read_text())
    lanes = []
    for key, label in LANES:
        fr = sorted((f for f in data["frames"] if f["impl"] == key),
                    key=lambda f: f["t"])
        for f in fr:
            f["img"] = Image.open(io.BytesIO(base64.b64decode(f["jpg"]))).convert("RGB")
        lanes.append({"key": key, "label": label, "frames": fr})
    T_END = max(l["frames"][-1]["t"] for l in lanes)
    if orbit and abs(orbit["t_end"] - T_END) > 1e-9:
        raise SystemExit("--orbit was rendered from different frames")

    P = a.panel
    pad, head, foot = 12, 40, 44
    W = pad + (P + pad) * len(lanes)
    H = 62 + head + P + foot + pad
    f_lane, f_num, f_lab = _font(15, True), _font(17, True), _font(9)
    f_clock, f_stamp, f_note = _font(30, True), _font(15, True), _font(10)

    tmp = Path(tempfile.mkdtemp())
    n_hold = int(a.hold * a.fps)
    view = ("orbit from the held-out view" if orbit else "held-out view")
    for i, (t, _) in enumerate(timeline(a.frames, n_hold, T_END)):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)

        d.text((pad + 2, 12), "Splats against the clock", font=f_num, fill=INK)
        clock = f"{t:6.1f}s"
        d.text((W - pad - d.textlength(clock, font=f_clock), 8), clock,
               font=f_clock, fill=INK)
        d.text((pad + 2, 38), SUBTITLE.format(view=view), font=f_note, fill=DIM)

        for j, ln in enumerate(lanes):
            x = pad + j * (P + pad)
            y = 62
            c = COL[ln["key"]]
            d.rectangle([x, y, x + P, y + head + P], fill=PANEL)
            d.rectangle([x, y, x + P, y + 3], fill=c)
            d.text((x + 9, y + 12), ln["label"], font=f_lane, fill=c)

            cur = current(ln["frames"], t)
            iy = y + head
            if cur is None:
                d.rectangle([x, iy, x + P, iy + P], fill=EMPTY)
                msg = "awaiting first checkpoint"
                d.text((x + (P - d.textlength(msg, font=f_note)) / 2, iy + P / 2),
                       msg, font=f_note, fill=EMPTY_INK)
            else:
                if orbit:
                    assert orbit["lanes"][ln["key"]][i] == cur["t"], (ln["key"], i)
                    src = Image.open(Path(a.orbit) / ln["key"] / f"{i:04d}.jpg")
                else:
                    src = cur["img"]
                im.paste(src.convert("RGB").resize((P, P), Image.LANCZOS), (x, iy))
                # readout
                ry = iy + P + 6
                for k, (lab, val) in enumerate((
                        ("PSNR", f"{cur['psnr']:.2f}"),
                        ("SSIM", f"{cur['ssim']:.4f}"),
                        ("SPLATS", fmt_splats(cur["n"])))):
                    cx = x + P * (k + .5) / 3
                    d.text((cx - d.textlength(lab, font=f_lab) / 2, ry), lab,
                           font=f_lab, fill=DIM)
                    d.text((cx - d.textlength(val, font=f_num) / 2, ry + 12), val,
                           font=f_num, fill=INK)
                # DONE stamp carries final quality: finishing first is not winning
                fin = ln["frames"][-1]
                if t >= fin["t"]:
                    txt, sub = "DONE", f"{fin['t']:.0f}s · {fin['psnr']:.2f} dB"
                    bw = max(d.textlength(txt, font=f_stamp),
                             d.textlength(sub, font=f_note)) + 16
                    bx, by = x + P - bw - 8, iy + P - 40
                    d.rectangle([bx, by, bx + bw, by + 34], fill=STAMP_BG,
                                outline=c, width=2)
                    d.text((bx + (bw - d.textlength(txt, font=f_stamp)) / 2, by + 3),
                           txt, font=f_stamp, fill=c)
                    d.text((bx + (bw - d.textlength(sub, font=f_note)) / 2, by + 20),
                           sub, font=f_note, fill=STAMP_SUB)
        im.save(tmp / f"f{i:04d}.png")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pal, src = tmp / "pal.png", tmp / "palsrc"
    # The palette is built from every frame plus 40 copies of the UI swatch,
    # so the lane colours hold their own entries (see palette_swatch).
    src.mkdir()
    n = a.frames + n_hold
    for i in range(n):
        (src / f"p{i:04d}.png").symlink_to(tmp / f"f{i:04d}.png")
    sw = tmp / "swatch.png"
    palette_swatch(W, H).save(sw)
    for k in range(40):
        (src / f"p{n + k:04d}.png").symlink_to(sw)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src / "p%04d.png"),
                    "-vf", "palettegen=max_colors=128:stats_mode=full", str(pal)],
                   check=True)
    # rectangle: only the changed region of each frame is stored, and the
    # headers and labels do not change. A coarser bayer pattern compresses
    # better than the finer one, which mattered once the camera moved.
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(a.fps),
                    "-i", str(tmp / "f%04d.png"), "-i", str(pal),
                    "-lavfi", "paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                    str(out)], check=True)
    bad = lane_colour_errors(Image.open(out), P, pad)
    if bad:
        raise SystemExit(f"GIF palette lost lane colours: {bad}")
    mp4 = out.with_suffix(".mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(a.fps),
                    "-i", str(tmp / "f%04d.png"), "-pix_fmt", "yuv420p",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-crf", "20", str(mp4)],
                   check=True)
    print(f"  {a.frames}+{n_hold} frames at {W}x{H}")
    print(f"    {out}  ({out.stat().st_size/1048576:.2f} MB)")
    print(f"    {mp4}  ({mp4.stat().st_size/1048576:.2f} MB)")


if __name__ == "__main__":
    main()
