# Bluetooth LE link from the XIAO (central) to a Petoi Bittle (Nordic-UART style peripheral).
import bluetooth, time
from micropython import const

_SCAN_RESULT = const(5); _SCAN_DONE = const(6); _CONNECT = const(7); _DISCONNECT = const(8)
_SVC_RESULT = const(9); _SVC_DONE = const(10); _CHR_RESULT = const(11); _CHR_DONE = const(12)
_NOTIFY = const(18)
SVC = bluetooth.UUID("6e400001-b5a3-f393-e0a9-e50e24dcca9e")
RX = bluetooth.UUID("6e400002-b5a3-f393-e0a9-e50e24dcca9e")   # we write
TX = bluetooth.UUID("6e400003-b5a3-f393-e0a9-e50e24dcca9e")   # dog notifies


class Dog:
    def __init__(self, name="BittleB0"):
        self.name = name
        self.ble = bluetooth.BLE()
        self.ble.active(True)
        self.ble.irq(self._irq)
        self.conn = None
        self.rx = self.tx = None
        self._rng = None
        self._found = None
        self._step = 0          # bumps on each completed stage
        self.buf = b""

    def _irq(self, ev, data):
        if ev == _SCAN_RESULT:
            at, addr, adt, rssi, adv = data
            adv = bytes(adv); i = 0
            while i + 1 < len(adv):
                l = adv[i]
                if l == 0:
                    break
                if adv[i + 1] in (8, 9) and self.name in adv[i + 2:i + 1 + l].decode("utf8", "replace"):
                    self._found = (at, bytes(addr))
                    self.ble.gap_scan(None)
                i += l + 1
        elif ev == _SCAN_DONE:
            self._step += 1
        elif ev == _CONNECT:
            self.conn = data[0]; self._step += 1
        elif ev == _DISCONNECT:
            self.conn = None; self.rx = self.tx = None; self._step += 1
        elif ev == _SVC_RESULT:
            c, s, e, u = data
            if u == SVC:
                self._rng = (s, e)
        elif ev == _SVC_DONE:
            self._step += 1
        elif ev == _CHR_RESULT:
            c, dh, vh, props, u = data
            if u == RX:
                self.rx = vh
            elif u == TX:
                self.tx = vh
        elif ev == _CHR_DONE:
            self._step += 1
        elif ev == _NOTIFY:
            self.buf += bytes(data[2])
            if len(self.buf) > 2000:
                self.buf = self.buf[-1000:]

    def _wait(self, s0, ms):
        t = time.ticks_ms()
        while self._step == s0 and time.ticks_diff(time.ticks_ms(), t) < ms:
            time.sleep_ms(10)
        return self._step != s0

    def connect(self, scan_ms=8000):
        self._found = None
        s = self._step
        self.ble.gap_scan(scan_ms, 30000, 30000, True)
        self._wait(s, scan_ms + 1000)
        if not self._found:
            raise OSError("dog not found: " + self.name)
        s = self._step
        self.ble.gap_connect(self._found[0], self._found[1])
        if not self._wait(s, 8000) or self.conn is None:
            raise OSError("connect failed")
        s = self._step
        self.ble.gattc_discover_services(self.conn)
        self._wait(s, 5000)
        if not self._rng:
            raise OSError("no UART service")
        s = self._step
        self.ble.gattc_discover_characteristics(self.conn, self._rng[0], self._rng[1])
        self._wait(s, 5000)
        if self.rx is None or self.tx is None:
            raise OSError("no UART characteristics")
        self.ble.gattc_write(self.conn, self.tx + 1, b"\x01\x00", 1)   # enable notifications
        time.sleep_ms(300)
        return True

    def send(self, cmd):
        """Send one OpenCat command, e.g. 'kwkF', 'kbalance', 'd'."""
        if self.conn is None:
            raise OSError("not connected")
        data = cmd.encode() + b"\n"
        for i in range(0, len(data), 20):
            self.ble.gattc_write(self.conn, self.rx, data[i:i + 20], 0)

    def read(self):
        b = self.buf; self.buf = b""
        return b

    def close(self):
        if self.conn is not None:
            try:
                self.ble.gap_disconnect(self.conn)
            except OSError:
                pass
