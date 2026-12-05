"""Cut each full recording in clips/ into one short clip per stage: clips/parts/NAME__NN_stage.mp4
Usage: python3 cut_clips.py [NAME ...]   (default: every clips/*.json)"""
import json, subprocess, sys, pathlib
C = pathlib.Path("clips"); P = C / "parts"; P.mkdir(exist_ok=True)
names = sys.argv[1:] or [p.stem for p in sorted(C.glob("*.json"))]
for n in names:
    m = json.loads((C / f"{n}.json").read_text())
    st = m["stages"] + [[m["duration_s"], "end"]]
    for i, ((t, s), (t2, _)) in enumerate(zip(st, st[1:])):
        if t2 - t < 1.5: continue
        out = P / f"{n}__{i:02d}_{s}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(C / f"{n}.mp4"), "-t", f"{t2 - t:.2f}",
                        "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-an", str(out)], check=True)
        print(f"{out.name:60s} {t2 - t:6.1f}s")
