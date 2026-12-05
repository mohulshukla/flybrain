import threading, os
"""Record the live demo page to MP4 clips (headless Chrome screencast -> ffmpeg).

    python3 record_clips.py NAME --seed 3 [--compare cut|mlp|lineartd] [--eyes photo] [--search turn]
                                  [--tps 24] [--port 8801] [--max-s 400]

Starts its own demo_live.py server, opens the page with ?record=1 at 1920x1080, records until the run
is done, then writes clips/NAME.mp4 plus clips/NAME_<stage>.mp4 cut at stage changes, and
clips/NAME.json (stage times, test results). Needs playwright (python) + Google Chrome + ffmpeg.
"""
import argparse, base64, json, os, subprocess, sys, time, urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--compare", default=None); ap.add_argument("--eyes", default=None)
ap.add_argument("--search", default=None); ap.add_argument("--tps", type=float, default=24)
ap.add_argument("--port", type=int, default=8801); ap.add_argument("--max-s", type=float, default=400)
ap.add_argument("--query", default="record=1"); ap.add_argument("--w", type=int, default=1920)
ap.add_argument("--h", type=int, default=1080)
a = ap.parse_args()
out = HERE / "clips"; out.mkdir(exist_ok=True)
fdir = Path(os.environ.get("CLIP_TMP", "/tmp")) / f"clip_{a.name}"; fdir.mkdir(parents=True, exist_ok=True)
for f in fdir.glob("*.jpg"): f.unlink()

cmd = [sys.executable, str(HERE / "demo_live.py"), "--real", "--port", str(a.port), "--seed", str(a.seed),
       "--tps", str(a.tps), "--paused"]
if a.compare: cmd += ["--compare", a.compare]
if a.eyes: cmd += ["--eyes", a.eyes]
if a.search: cmd += ["--search", a.search]
srv = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
base = f"http://localhost:{a.port}"
def get(path, data=None):
    req = urllib.request.Request(base + path, data=json.dumps(data).encode() if data else None)
    return json.loads(urllib.request.urlopen(req, timeout=5).read())
for _ in range(100):
    try: get("/state"); break
    except Exception: time.sleep(0.3)

frames, stages = [], []
try:
    with sync_playwright() as pw:
        br = pw.chromium.launch(channel="chrome", headless=True,
                                args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist", "--hide-scrollbars", f"--window-size={a.w},{a.h + 87}"])
        pg = br.new_context(no_viewport=True).new_page()
        pg.goto(f"{base}/?{a.query}"); pg.wait_for_timeout(2500)
        cdp = pg.context.new_cdp_session(pg)
        assert pg.evaluate("innerHeight") == a.h, pg.evaluate("[innerWidth, innerHeight]")
        stopping = []
        def on_frame(ev):
            if stopping: return
            p = fdir / f"{len(frames):06d}.jpg"
            p.write_bytes(base64.b64decode(ev["data"])); frames.append((ev["metadata"]["timestamp"], p))
            cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})
        cdp.on("Page.screencastFrame", on_frame)
        cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "maxWidth": a.w, "maxHeight": a.h, "everyNthFrame": 1})
        get("/control", {"cmd": "resume"})
        t0 = time.time(); last = None; done_at = None
        while time.time() - t0 < a.max_s:
            pg.wait_for_timeout(400)
            st = get("/state")
            if st["stage"] != last:
                last = st["stage"]; stages.append((time.time(), last)); (fdir / "stages.json").write_text(json.dumps(stages))
            if st.get("done") and done_at is None: done_at = time.time()
            if done_at and time.time() - done_at > 6: break
        stopping.append(1)
        if len(frames) < 5: raise SystemExit("no frames captured")
        ts0 = frames[0][0]
        lst = fdir / "list.txt"
        with open(lst, "w") as f:
            for i, (t, p) in enumerate(frames):
                d = (frames[i + 1][0] - t) if i + 1 < len(frames) else 0.04
                f.write(f"file '{p}'\nduration {max(d, 0.001):.4f}\n")
            f.write(f"file '{frames[-1][1]}'\n")
        full = out / f"{a.name}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-vf", f"fps=30,scale={a.w}:{a.h}:force_original_aspect_ratio=decrease,pad={a.w}:{a.h}:(ow-iw)/2:(oh-ih)/2:color=0xEEE8DC,format=yuv420p",
                        "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", str(full)], check=True)
        dur = frames[-1][0] - ts0
        # stage cut points: wall time -> video time (screencast timestamps are epoch seconds)
        cuts = [(max(0.0, t - ts0 - 0.6), s) for t, s in stages if s]
        meta = {"name": a.name, "seed": a.seed, "compare": a.compare, "eyes": a.eyes, "search": a.search, "tps": a.tps,
                "duration_s": round(dur, 1), "frames": len(frames), "stages": [(round(t, 1), s) for t, s in cuts],
                "page_text_at_end": ""}
        (out / f"{a.name}.json").write_text(json.dumps(meta, indent=1))
        try:
            threading.Timer(8, lambda: (srv.terminate(), os._exit(0))).start()      # teardown has hung before: never wait on it
            meta["page_text_at_end"] = pg.evaluate("document.body.innerText")[:1500]
            (out / f"{a.name}.json").write_text(json.dumps(meta, indent=1))
        except Exception: pass
        srv.terminate()
        print(json.dumps({k: meta[k] for k in ("name", "duration_s", "frames", "stages")}))
        sys.stdout.flush(); os._exit(0)
finally:
    srv.terminate()
