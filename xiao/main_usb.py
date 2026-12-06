# XIAO ESP32S3 Sense: capture 160x120 RGB565, box-average 4x4 on the board,
# stream 40x30 RGB565 over USB serial (the USB link tops out near 11 KB/s).
# Frame = b'FLYF' + uint16 w + uint16 h (little-endian) + w*h*2 bytes (big-endian RGB565)
import sys, time, struct
from camera import Camera, FrameSize, PixelFormat
time.sleep(1.5)  # window to Ctrl-C before streaming starts
cam = Camera(frame_size=FrameSize.QQVGA, pixel_format=PixelFormat.RGB565, init=False)
cam.init()

@micropython.viper
def shrink(src, dst):
    s = ptr8(src); d = ptr8(dst)
    for y in range(30):
        for x in range(40):
            r = 0; g = 0; b = 0
            for dy in range(4):
                o = ((y * 4 + dy) * 160 + x * 4) * 2
                for dx in range(4):
                    v = (s[o] << 8) | s[o + 1]
                    r += v >> 11; g += (v >> 5) & 63; b += v & 31
                    o += 2
            v = ((r >> 4) << 11) | ((g >> 4) << 5) | (b >> 4)
            i = (y * 40 + x) * 2
            d[i] = v >> 8; d[i + 1] = v & 255

out = sys.stdout.buffer
small = bytearray(40 * 30 * 2)
hdr = b'FLYF' + struct.pack('<HH', 40, 30)
while True:
    f = cam.capture()
    shrink(f, small)
    out.write(hdr)
    out.write(small)
