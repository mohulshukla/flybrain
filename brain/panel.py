"""Control panel for the dog: http://127.0.0.1:8791  (talks to dogd.py on port 8790)."""
import json, socket, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

lock = threading.Lock()
ALLOWED = {"up", "rest", "sit", "balance", "wkF", "wkL", "wkR", "bk", "bkL", "bkR", "vtL", "vtR", "crF", "hi",
           "jmp", "bf"}   # jmp = jump, bf = backflip (both built into the firmware: InstinctBittleESP.h)

# Twerk is not a built-in skill. Front legs hold the standing pose; the rear end lowers part of
# the way toward the firmware's "sit" pose and back up, slowly, in small steps (stand: rear
# shoulders 10/11 = 30, knees 14/15 = 30; sit: shoulders 105, knees -45). Any other command
# cancels it.
def _rear(frac):
    sh = round(30 + frac * 75); kn = round(30 - frac * 75)
    return f"raw i 10 {sh} 11 {sh} 14 {kn} 15 {kn}"


TWERK_DEPTH = 0.25                     # fraction of the way to "sit"; raise for a deeper dip
TWERK_POSES = tuple(_rear(f * TWERK_DEPTH) for f in (0.5, 1.0, 0.5, 0.0))
TWERK_CYCLES = 6
_twerk_stop = threading.Event()

# Backflip: the firmware's own "bf" behaviour (InstinctBittleESP.h), uploaded as a temporary
# skill with the 'K' token so the push-off can be faster. Row = 16 joint angles (x2, the
# skill's angle ratio) + speed, delay, trigger axis, trigger angle. Row 2 is the push-off: its
# speed is 32 (4 deg per step) in the firmware; 0 means "go there at once" (full power).
BF_HEADER = [-6, 0, 0, 2, 0, 0, 0]
BF_ROWS = [
    [-35, 0, 0, 0, 0, 0, 0, 0, 27, 27, 27, 27, -9, -9, -9, -9, 8, 2, 0, 0],
    [-35, 0, 0, 0, 0, 0, 0, 0, 5, 5, -23, -23, 50, 50, 22, 22, 32, 0, 0, 0],
    [-35, 0, 0, 0, 0, 0, 0, 0, -6, -6, 30, 30, -18, -18, 67, 67, 0, 0, -1, 110],
    [-35, 0, 0, 0, 0, 0, 0, 0, 30, 30, 57, 57, -18, -18, -30, -30, 48, 0, 0, 0],
    [18, 0, 0, 0, 0, 0, 0, 0, 33, 33, 57, 57, -22, -22, -30, -30, 48, 6, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 15, 15, 15, 15, 15, 15, 15, 15, 8, 2, 0, 0],
]
BF_PUSH_SPEED = {"bf_strong": 80, "bf_max": 0}


def backflip_cmd(push_speed):
    rows = [r[:] for r in BF_ROWS]
    rows[1][16] = push_speed
    vals = BF_HEADER + [v for r in rows for v in r]
    assert all(-128 <= v <= 125 for v in vals)
    return "bin " + (b"K" + bytes(v & 255 for v in vals) + b"~").hex()


def twerk():
    _twerk_stop.clear()
    dog("up")
    if _twerk_stop.wait(1.2):
        return
    for _ in range(TWERK_CYCLES):
        for pose in TWERK_POSES:
            if _twerk_stop.is_set():
                return
            dog(pose)          # one small step every ~0.5 s (Bluetooth command spacing)
    if not _twerk_stop.is_set():
        dog("up")


def dog(cmd: str) -> str:
    with lock:
        try:
            with socket.create_connection(("127.0.0.1", 8790), timeout=3) as s:
                f = s.makefile("rw")
                f.write(cmd + "\n"); f.flush()
                return f.readline().strip()
        except OSError as e:
            return "ERR daemon: " + str(e)


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Dog control</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f6f5f2;--card:#fff;--ink:#1c1b19;--mute:#6b6862;--line:#dedbd4;--go:#1f6f4a;--stop:#b3261e;--acc:#2a5bd7}
@media(prefers-color-scheme:dark){:root{--bg:#161614;--card:#1f1f1c;--ink:#ecebe6;--mute:#9a978f;--line:#33322e;--go:#4fb286;--stop:#ef6a5f;--acc:#7ea2ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.4 -apple-system,system-ui,sans-serif}
main{max-width:560px;margin:0 auto;padding:20px 16px}
h1{font-size:18px;margin:0 0 12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px;margin-bottom:12px}
.stat{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;text-align:center}
.stat b{display:block;font-size:20px;font-variant-numeric:tabular-nums}.stat span{color:var(--mute);font-size:12px}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;background:var(--stop);margin-right:6px}.dot.on{background:var(--go)}
.pad{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
button{font:inherit;font-weight:600;padding:16px 8px;border-radius:10px;border:1px solid var(--line);background:var(--bg);color:var(--ink);cursor:pointer}
button:active,button.hot{background:var(--acc);color:#fff;border-color:var(--acc)}
button.stop{background:var(--stop);color:#fff;border-color:var(--stop)}
.row{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:8px}
small{color:var(--mute)}#log{color:var(--mute);font-size:12px;min-height:1.4em;margin-top:8px}
</style></head><body><main>
<h1><span class="dot" id="dot"></span>BittleB0 control</h1>
<div class="card stat">
 <div><b id="volt">–</b><span>battery V</span></div>
 <div><b id="pitch">–</b><span>pitch °</span></div>
 <div><b id="roll">–</b><span>roll °</span></div>
</div>
<div class="card">
 <div class="pad">
  <button data-c="vtL">⟲ Spin left</button><button data-c="wkF">▲ Forward</button><button data-c="vtR">Spin right ⟳</button>
  <button data-c="wkL">◀ Curve left</button><button class="stop" data-c="up">■ STOP</button><button data-c="wkR">Curve right ▶</button>
  <button data-c="crF">Crawl</button><button data-c="bk">▼ Back</button><button data-c="hi">Wave</button>
 </div>
 <div class="row">
  <button data-c="up">Stand (base)</button><button data-c="sit">Sit</button><button data-c="rest">Rest (lie down)</button>
 </div>
 <div id="log"></div>
 <small>Keys: arrows / WASD move, Q E spin, space = stop, R = rest. A move keeps going until you press STOP.</small>
</div>
<div class="card">
 <b>Tricks</b> <small>— remove the camera, antenna and power bank first; jump and backflip can throw them off or land the dog on its open board.</small>
 <div class="row">
  <button data-c="jmp" data-warn="Jump? Clear space, nothing loose on the dog.">Jump</button>
  <button data-c="twerk">Twerk</button>
  <button data-c="bf" data-warn="Backflip (stock)? Soft surface, nothing loose on the dog.">Backflip</button>
 </div>
 <div class="row">
  <button data-c="bf_strong" data-warn="Backflip STRONG: faster push-off than stock. Soft surface, nothing loose on the dog.">Backflip strong</button>
  <button data-c="bf_max" data-warn="Backflip MAX: push-off at full servo speed. Soft surface, stand back.">Backflip max</button>
  <button class="stop" data-c="up">■ STOP</button>
 </div>
</div>
</main><script>
const log=document.getElementById('log');
async function send(c){log.textContent='→ '+c;try{const r=await fetch('/cmd?c='+c,{method:'POST'});log.textContent='→ '+c+' : '+await r.text()}catch(e){log.textContent='panel server not reachable'}}
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{if(b.dataset.warn&&!confirm(b.dataset.warn))return;send(b.dataset.c)});
const keys={ArrowUp:'wkF',w:'wkF',ArrowDown:'bk',s:'bk',ArrowLeft:'wkL',a:'wkL',ArrowRight:'wkR',d:'wkR',q:'vtL',e:'vtR',' ':'up',r:'rest'};
addEventListener('keydown',ev=>{const c=keys[ev.key];if(c&&!ev.repeat){ev.preventDefault();send(c)}});
async function poll(){try{const s=await (await fetch('/status')).json();
 document.getElementById('dot').className='dot'+(s.ok?' on':'');
 document.getElementById('volt').textContent=s.volt??'–';document.getElementById('pitch').textContent=s.pitch??'–';document.getElementById('roll').textContent=s.roll??'–';
}catch(e){document.getElementById('dot').className='dot'}setTimeout(poll,1000)}
poll();
</script></body></html>"""

_volt = {"v": None, "t": 0.0}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body: bytes, ctype="text/plain"):
        self.send_response(200); self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/status"):
            r = dog("imu"); out = {"ok": False}
            p = r.split()
            if len(p) == 4:
                try:
                    out = {"ok": float(p[3]) < 3.0, "pitch": round(float(p[1])), "roll": round(float(p[2]))}
                except ValueError:
                    pass
            if out["ok"] and time.time() - _volt["t"] > 20:
                v = dog("volt")
                try:
                    _volt["v"] = round(float(v), 2)
                except ValueError:
                    pass
                _volt["t"] = time.time()
            out["volt"] = _volt["v"]
            self._send(json.dumps(out).encode(), "application/json")
        else:
            self._send(PAGE.encode(), "text/html")

    def do_POST(self):
        c = self.path.split("c=")[-1] if "c=" in self.path else ""
        if c == "twerk":
            threading.Thread(target=twerk, daemon=True).start()
            self._send(b"ok (twerking ~8 s)")
            return
        if c in BF_PUSH_SPEED:
            _twerk_stop.set()
            self._send(dog(backflip_cmd(BF_PUSH_SPEED[c])).encode())
            return
        if c == "bf":
            _twerk_stop.set()
            self._send(dog("quiet bf").encode())
            return
        if c in ALLOWED:
            _twerk_stop.set()
        self._send((dog(c) if c in ALLOWED else "not allowed").encode())


ThreadingHTTPServer(("127.0.0.1", 8791), H).serve_forever()
