"""Cut each full recording in clips/ into short clips: clips/parts/NAME__N_stage.mp4
(training, each room, all the tests together). The full recordings are left untouched.
Usage: python3 cut_clips.py [NAME ...]   (default: every clips/*.json)"""
import json, subprocess, sys, pathlib
C = pathlib.Path("clips"); P = C / "parts"; P.mkdir(exist_ok=True)
ROOMS = ("kitchen", "living_room", "workshop", "mat_room")
names = sys.argv[1:] or [p.stem for p in sorted(C.glob("*.json"))]
for n in names:
    m = json.loads((C / f"{n}.json").read_text()); st = m["stages"]; end = m["duration_s"]
    segs = [(0.0, "training")] + [(t, s) for t, s in st if s in ROOMS]
    tests = [t for t, s in st if s not in ROOMS and s not in ("train", "check", "done")]
    if tests: segs.append((tests[0], "tests"))
    for i, (t, s) in enumerate(segs):
        t2 = segs[i + 1][0] if i + 1 < len(segs) else end
        out = P / f"{n}__{i + 1}_{s}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(C / f"{n}.mp4"), "-t", f"{t2 - t:.2f}",
                        "-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an", str(out)], check=True)
        print(f"{out.name:62s} {t2 - t:6.1f}s", flush=True)
