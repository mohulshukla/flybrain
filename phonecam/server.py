"""iPhone-as-camera over Wi-Fi/hotspot.

The phone opens https://[<mac-ip>]:8443/ in Safari, allows the camera, and the
page POSTs small JPEG frames to /frame as fast as the link allows. The latest
frame is kept in memory.

  - Run standalone:   uv run python ../phonecam/server.py
  - Watch on the Mac: https://localhost:8443/view
  - Use from code:    from server import PhoneCam; cam = PhoneCam().start(); img = cam.latest()

Only stdlib + numpy + Pillow (both already in the starter-kit venv).
"""
from __future__ import annotations

import io
import socket
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent

PHONE_PAGE = b"""<!doctype html><html><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>phonecam</title>
<style>body{margin:0;background:#111;color:#eee;font:16px -apple-system,sans-serif;text-align:center}
video{width:100%;max-height:70vh}button{font-size:22px;padding:14px 28px;margin:16px;border-radius:10px}</style>
</head><body>
<video id=v playsinline muted autoplay></video>
<div><button id=b>Start camera</button></div><div id=s>idle</div>
<script>
const v=document.getElementById('v'),s=document.getElementById('s'),b=document.getElementById('b');
const W=320,H=240,c=document.createElement('canvas');c.width=W;c.height=H;const g=c.getContext('2d');
let n=0,t0=performance.now();
async function loop(){
  g.drawImage(v,0,0,W,H);
  const blob=await new Promise(r=>c.toBlob(r,'image/jpeg',0.55));
  try{await fetch('/frame',{method:'POST',body:blob});n++;}catch(e){s.textContent='send error: '+e;await new Promise(r=>setTimeout(r,500));}
  const dt=(performance.now()-t0)/1000;if(dt>1){s.textContent='streaming '+(n/dt).toFixed(1)+' fps';n=0;t0=performance.now();}
  requestAnimationFrame(loop);
}
b.onclick=async()=>{
  try{
    const st=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:'environment'},width:{ideal:640},height:{ideal:480}}});
    v.srcObject=st;await v.play();b.style.display='none';loop();
  }catch(e){s.textContent='camera error: '+e;}
};
</script></body></html>"""

VIEW_PAGE = b"""<!doctype html><html><head><meta charset=utf-8><title>phonecam view</title>
<style>body{margin:0;background:#111;color:#eee;font:14px sans-serif}img{width:640px;image-rendering:pixelated}</style></head>
<body><img id=i><div id=s></div><script>
const i=document.getElementById('i'),s=document.getElementById('s');
setInterval(async()=>{const r=await fetch('/stats');s.textContent=await r.text();i.src='/latest.jpg?'+Date.now();},150);
</script></body></html>"""


class _State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.t = 0.0
        self.count = 0


def _handler(state: _State):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p == "/":
                self._send(200, PHONE_PAGE, "text/html")
            elif p == "/view":
                self._send(200, VIEW_PAGE, "text/html")
            elif p == "/latest.jpg":
                with state.lock:
                    j = state.jpeg
                self._send(200, j, "image/jpeg") if j else self._send(404, b"no frame yet", "text/plain")
            elif p == "/stats":
                with state.lock:
                    age = time.time() - state.t if state.t else -1
                    msg = f"frames={state.count} last_frame_age={age:.2f}s"
                self._send(200, msg.encode(), "text/plain")
            else:
                self._send(404, b"", "text/plain")

        def do_POST(self):
            if self.path != "/frame":
                return self._send(404, b"", "text/plain")
            n = int(self.headers.get("Content-Length", 0))
            data = self.rfile.read(n)
            with state.lock:
                state.jpeg, state.t = data, time.time()
                state.count += 1
            self._send(204, b"", "text/plain")

    return H


class _V6Server(ThreadingHTTPServer):
    address_family = socket.AF_INET6
    daemon_threads = True

    def server_bind(self):
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)  # also accept IPv4
        super().server_bind()


class PhoneCam:
    def __init__(self, port: int = 8443) -> None:
        self.port = port
        self.state = _State()
        self.httpd: _V6Server | None = None

    def start(self) -> "PhoneCam":
        self.httpd = _V6Server(("::", self.port), _handler(self.state))
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(HERE / "cert.pem", HERE / "key.pem")
        self.httpd.socket = ctx.wrap_socket(self.httpd.socket, server_side=True)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def latest(self, max_age: float = 1.0):
        """Newest frame as an RGB uint8 numpy array (H, W, 3), or None if stale/missing."""
        import numpy as np
        from PIL import Image

        with self.state.lock:
            j, t = self.state.jpeg, self.state.t
        if j is None or time.time() - t > max_age:
            return None
        return np.asarray(Image.open(io.BytesIO(j)).convert("RGB"))


def mac_addresses() -> list[str]:
    out = []
    for fam in (socket.AF_INET6, socket.AF_INET):
        try:
            for info in socket.getaddrinfo(socket.gethostname(), None, fam):
                a = info[4][0]
                if not a.startswith(("fe80", "127.", "::1")):
                    out.append(a)
        except socket.gaierror:
            pass
    return sorted(set(out))


if __name__ == "__main__":
    cam = PhoneCam().start()
    print("phonecam running on port", cam.port)
    print("On the iPhone (Safari), open one of:")
    for a in mac_addresses():
        print(f"   https://[{a}]:{cam.port}/" if ":" in a else f"   https://{a}:{cam.port}/")
    print(f"Watch on the Mac: https://localhost:{cam.port}/view")
    try:
        while True:
            time.sleep(5)
            with cam.state.lock:
                print(f"frames={cam.state.count}")
    except KeyboardInterrupt:
        pass
