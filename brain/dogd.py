"""dogd: grab the Bittle over Bluetooth and HOLD it, so nobody else can connect.

Keeps retrying until the dog is found, then stays connected and takes one-line commands on
127.0.0.1:8790:   up | rest | wkF | wkL | wkR | vtL | vtR | bk | crF | imu | volt | raw <tokens> | bin <hex> | quiet <skill>
Run:  uv run flybrain-bittle ble-run -- uv run python ../brain/dogd.py BittleB0
"""
import socket, sys, time, threading
from flybrain_edge.bittle import Bittle, open_transport

NAME = sys.argv[1] if len(sys.argv) > 1 else "BittleB0"   # a BLE name, or a /dev/cu.* USB port
PORT = 8790
dog = None
lock = threading.Lock()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def connect():
    global dog
    while True:
        try:
            b = Bittle(open_transport(port=NAME) if NAME.startswith("/dev/") else open_transport(ble=NAME))
            b.connect()
            b.poll_imu(10.0)
            dog = b
            log("CONNECTED to", NAME)
            return
        except Exception as e:  # not advertising, out of range, held by someone else
            log("waiting for dog:", str(e)[:90])
            time.sleep(1.0)


def handle(cmd: str) -> str:
    global dog
    if dog is None or not dog.connected:
        return "ERR not connected"
    try:
        if cmd == "imu":
            s = dog.latest_sample
            return "none" if s is None else f"{s.yaw_deg:.1f} {s.pitch_deg:.1f} {s.roll_deg:.1f} {time.monotonic()-s.t:.2f}"
        if cmd == "volt":
            return str(dog.read_voltage())
        if cmd == "rest":
            dog.rest(); return "ok"
        if cmd.startswith("bin ") or cmd.startswith("quiet "):
            # Flips: pause the 10 Hz IMU polling so no query lands mid-behaviour, resume after 5 s.
            dog.stop_poll_imu()
            if cmd.startswith("bin "):          # binary command, e.g. a 'K' skill upload (hex)
                dog.send(bytes.fromhex(cmd[4:]), echo=None, timeout=1.0)
            else:
                dog.skill(cmd[6:], wait=False)
            threading.Timer(5.0, lambda: dog is not None and dog.poll_imu(10.0)).start()
            return "ok"
        if cmd.startswith("raw "):
            r = dog.send((cmd[4:] + "\n").encode(), echo=None, timeout=1.5)
            return "ok " + repr(r)
        smp = dog.latest_sample
        if smp is not None and time.monotonic() - smp.t > 6.0:
            return "ERR link stale (no sensor data for %.0fs)" % (time.monotonic() - smp.t)
        ok = dog.skill(cmd, wait=False)
        return "ok" if ok else "ERR"
    except Exception as e:
        return "ERR " + str(e)[:80]


def watchdog():
    global dog
    while True:
        time.sleep(1.0)
        stale = False
        if dog is not None and dog.connected:
            smp = dog.latest_sample
            stale = smp is not None and time.monotonic() - smp.t > 6.0   # IMU is polled at 10 Hz
        if dog is not None and (stale or not dog.connected):
            log("LOST the dog, reconnecting")
            try:
                dog.close(rest=False)
            except Exception:
                pass
            dog = None
            connect()


connect()
threading.Thread(target=watchdog, daemon=True).start()
srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", PORT)); srv.listen(4)
log("listening on", PORT)
try:
    while True:
        c, _ = srv.accept()
        with c:
            f = c.makefile("rw")
            for line in f:
                line = line.strip()
                if not line:
                    continue
                with lock:
                    r = handle(line)
                f.write(r + "\n"); f.flush()
finally:
    if dog is not None:
        dog.close()
