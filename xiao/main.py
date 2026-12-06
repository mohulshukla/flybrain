# XIAO ESP32S3 Sense: wireless eye. Joins Wi-Fi (wifi.json), then broadcasts 80x60 RGB565 frames over UDP.
import sys, time, struct, json, socket, network, machine
from camera import Camera, FrameSize, PixelFormat

time.sleep(1.5)  # window to Ctrl-C over USB
cfg = json.load(open("wifi.json"))
wlan = network.WLAN(network.STA_IF)
wlan.active(True)
try:
    wlan.config(txpower=15)
except Exception:
    pass
if not wlan.isconnected():
    try:
        wlan.connect(cfg["ssid"], cfg["password"])
    except OSError:
        pass  # already connecting after a soft reset
t = time.ticks_ms()
while not wlan.isconnected():
    if time.ticks_diff(time.ticks_ms(), t) > 30000:
        print("WIFI FAILED status", wlan.status())
        t = time.ticks_ms()
        wlan.disconnect(); time.sleep(1); wlan.connect(cfg["ssid"], cfg["password"])
    time.sleep_ms(200)
ip, mask, gw, dns = wlan.ifconfig()
print("WIFI OK", ip)
bcast = ".".join(str((int(a) | (~int(m) & 255))) for a, m in zip(ip.split("."), mask.split(".")))

cam = Camera(frame_size=FrameSize.QQVGA, pixel_format=PixelFormat.RGB565, init=False)
cam.init()
W, H = 80, 60

@micropython.viper
def shrink(src, dst):
    s = ptr8(src); d = ptr8(dst)
    for y in range(60):
        for x in range(80):
            r = 0; g = 0; b = 0
            for dy in range(2):
                o = ((y * 2 + dy) * 160 + x * 2) * 2
                for dx in range(2):
                    v = (s[o] << 8) | s[o + 1]
                    r += v >> 11; g += (v >> 5) & 63; b += v & 31
                    o += 2
            v = ((r >> 2) << 11) | ((g >> 2) << 5) | (b >> 2)
            i = (y * 80 + x) * 2
            d[i] = v >> 8; d[i + 1] = v & 255

small = bytearray(W * H * 2)
mv = memoryview(small)
udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
    udp.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
except Exception:
    pass
# Frames go out as UDP broadcast on port 8801 (works even when the laptop has no IPv4 address
# on the hotspot). Packet = b'FF' + uint16 frame + uint8 chunk + uint8 nchunks + uint8 w + uint8 h + data
CH = 1200
NCH = (len(small) + CH - 1) // CH
fid = 0
while True:
    t0 = time.ticks_ms()
    shrink(cam.capture(), small)
    fid = (fid + 1) & 0xFFFF
    for k in range(NCH):
        pkt = b"FF" + struct.pack("<HBBBB", fid, k, NCH, W, H) + bytes(mv[k * CH:(k + 1) * CH])
        try:
            udp.sendto(pkt, ("255.255.255.255", 8801))
        except OSError:
            time.sleep_ms(5)
        time.sleep_ms(2)
    if not wlan.isconnected():
        machine.reset()
    dt = time.ticks_diff(time.ticks_ms(), t0)
    if dt < 100:
        time.sleep_ms(100 - dt)
