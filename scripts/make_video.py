#!/usr/bin/env python3
"""Assemble the Warmstart demo video from captured dashboard frames.

Inputs (produced by the capture session):
  demo/captures/NN-name.png      real screenshots of the running app
  demo/captures/events.json      {scenes:[{png,scene,wav,caption,min_dur}],
                                  events:[{scene,x,y,t_click}]}
  demo/narration/<id>.wav        narration segments (PowerShell TTS)

Output: demo/warmstart-demo.mp4 (~85-89 s, 1920x1080)

The mouse cursor and click ripples are drawn at the exact coordinates
recorded while driving the real UI; every latency figure in captions is the
value the live API returned in that take.
"""
import json
import os
import struct
import subprocess
import sys
import zlib

W, H = 1920, 1080
SCALE = 2  # captures are at device-pixel ratio 2


def write_png(path, w, h, rgba_rows):
    raw = b"".join(b"\x00" + row for row in rgba_rows)
    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c))
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw))
           + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


def make_overlays(caps):
    """Cursor arrow (white with black outline) and a click ripple ring."""
    cw, ch = 20, 30
    poly = [(0, 0), (0, 22), (5, 17), (9, 26), (12, 24), (8, 16), (15, 15)]
    def inside(x, y):
        n = len(poly)
        hit = False
        j = n - 1
        for i in range(n):
            xi, yi = poly[i]
            xj, yj = poly[j]
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi):
                hit = not hit
            j = i
        return hit
    rows = []
    for y in range(ch):
        row = bytearray()
        for x in range(cw):
            if inside(x, y):
                row += bytes([255, 255, 255, 255])
            elif inside(x - 1, y) or inside(x + 1, y) or inside(x, y - 1) or inside(x, y + 1) or inside(x - 1, y - 1) or inside(x + 1, y + 1):
                row += bytes([0, 0, 0, 255])
            else:
                row += bytes([0, 0, 0, 0])
        rows.append(bytes(row))
    write_png(os.path.join(caps, "cursor.png"), cw, ch, rows)

    d = 72
    r0, r1 = 26, 34
    rows = []
    for y in range(d):
        row = bytearray()
        for x in range(d):
            dist = ((x - d / 2) ** 2 + (y - d / 2) ** 2) ** 0.5
            if r0 <= dist <= r1:
                row += bytes([255, 235, 59, 220])
            else:
                row += bytes([0, 0, 0, 0])
        rows.append(bytes(row))
    write_png(os.path.join(caps, "ring.png"), d, d, rows)


def ffprobe_dur(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("FAILED:", " ".join(cmd)[:300])
        print(r.stderr[-3000:])
        sys.exit(1)


def scene_clip(png, wav, events, cursor, ring, out, caption, min_dur=6.0):
    dur = (ffprobe_dur(wav) + 0.8) if wav and os.path.exists(wav) else None
    dur = max(dur or min_dur, min_dur)
    fc = [f"[0:v]scale={W}:{H}:flags=lanczos,setsar=1,format=yuva420p[bg]"]
    chain = "[bg]"
    for i, e in enumerate(events):
        x, y = int(e["x"] * SCALE), int(e["y"] * SCALE)
        t0 = float(e.get("t_click", 1.2))
        nxt = f"[cur{i}]"
        fc.append(f"{chain}[1:v]overlay=x={x}:y={y}:eval=frame:n=1{nxt}")
        fc.append(f"{nxt}[2:v]overlay=x={x-36}:y={y-36}:"
                  f"enable='between(t,{t0},{t0+0.5})':eval=frame:n=1[rip{i}]")
        chain = f"[rip{i}]"
    if not events:  # cursor still parked mid-screen for visual life
        fc.append(f"{chain}[1:v]overlay=x={W//2}:y={H//2}:eval=frame:n=1[noev]")
        chain = "[noev]"
    if caption:
        esc = caption.replace(":", "\\:").replace("'", "")
        fc.append(f"{chain}drawbox=x=0:y=ih-92:w=iw:h=92:color=black@0.55:t=fill,"
                  f"drawtext=fontfile=C\\\\:/Windows/Fonts/arial.ttf:text='{esc}':"
                  f"fontsize=28:fontcolor=white:x=48:y=h-64,format=yuv420p[vout]")
    else:
        fc.append(f"{chain}format=yuv420p[vout]")
    cmd = [FFMPEG, "-y", "-loop", "1", "-i", png, "-i", cursor, "-i", ring,
           "-t", str(dur)]
    if wav and os.path.exists(wav):
        cmd += ["-i", wav]
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=22050:cl=mono", "-shortest"]
    cmd += ["-filter_complex", ";".join(fc), "-map", "[vout]", "-map", "3:a",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20",
            "-c:a", "aac", "-ar", "22050", "-ac", "1", "-b:a", "96k",
            "-r", "25", "-t", str(dur), out]
    run(cmd)
    return dur


FFMPEG = os.environ.get("FFMPEG", "ffmpeg")


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(root)
    caps = "demo/captures"
    with open(os.path.join(caps, "events.json")) as f:
        meta = json.load(f)
    make_overlays(caps)
    clips, total = [], 0.0
    for i, sc in enumerate(meta["scenes"]):
        png = os.path.join(caps, sc["png"])
        wav = os.path.join("demo/narration", sc["wav"]) if sc.get("wav") else None
        ev = [e for e in meta["events"] if e.get("scene") == sc["scene"]]
        out = os.path.join(caps, f"clip_{i:02d}.mp4")
        d = scene_clip(png, wav, ev, os.path.join(caps, "cursor.png"),
                       os.path.join(caps, "ring.png"), out,
                       sc.get("caption", ""), sc.get("min_dur", 6.0))
        clips.append(out)
        total += d
        print(f"clip {i:02d} {sc['scene']}: {d:.1f}s")
    lst = os.path.join(caps, "clips.txt")
    with open(lst, "w", newline="\n") as f:
        for c in clips:
            f.write(f"file '{os.path.abspath(c)}'\n")
    run([FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", lst,
         "-c:v", "libx264", "-preset", "medium", "-crf", "19",
         "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
         "demo/warmstart-demo.mp4"])
    print(f"total {total:.1f}s -> demo/warmstart-demo.mp4")


if __name__ == "__main__":
    main()
