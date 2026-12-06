"""Receive frames from the XIAO wireless eye (UDP broadcast, port 8801)."""
import socket, struct, threading, time
import numpy as np


class Eye:
    def __init__(self, port: int = 8801):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        except OSError:
            pass
        self.sock.bind(("", port))
        self.sock.settimeout(1.0)
        self.frame = None        # latest HxWx3 uint8 RGB
        self.t = 0.0             # time.monotonic() of the latest frame
        self.n = 0               # complete frames
        self.dropped = 0         # frames shown with some stale pixels
        self._buf = None
        self._got = 0
        self._fid = None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            try:
                p, _ = self.sock.recvfrom(2048)
            except OSError:
                continue
            if len(p) < 8 or p[:2] != b"FF":
                continue
            fid, k, n, w, h = struct.unpack("<HBBBB", p[2:8])
            size = w * h * 2
            if self._buf is None or len(self._buf) != size:
                self._buf = bytearray(size)
            if fid != self._fid:
                # a new frame started: publish the previous one. Chunks lost on the air keep the
                # pixels of the frame before (broadcast Wi-Fi drops about 1 packet in 10).
                if self._fid is not None and self._got:
                    if self._got < n:
                        self.dropped += 1          # frames published with stale chunks
                    arr = np.frombuffer(bytes(self._buf), dtype=">u2").reshape(h, w)
                    self.frame = np.stack([(arr >> 11) << 3, ((arr >> 5) & 63) << 2, (arr & 31) << 3], -1).astype(np.uint8)
                    self.t = time.monotonic(); self.n += 1
                self._fid, self._got = fid, 0
            off = k * 1200
            self._buf[off:off + len(p) - 8] = p[8:]
            self._got += 1

    def fresh(self, max_age: float = 0.6):
        return self.frame if time.monotonic() - self.t < max_age else None
