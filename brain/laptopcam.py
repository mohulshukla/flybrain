"""Use the MacBook's own camera as the overhead eye: no phone, no internet, no lag.

Captures the built-in camera, crops to 4:3 and posts JPEG frames to the phonecam server
(https://localhost:8443/frame), so forager.py / mb_forager.py read it exactly like the phone.
    .venv/bin/python ../brain/laptopcam.py [camera index, default 1]
"""
import ssl, sys, time, urllib.request
import cv2

idx = int(sys.argv[1]) if len(sys.argv) > 1 else 1
ctx = ssl._create_unverified_context()
cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
n, t0 = 0, time.time()
while True:
    ok, fr = cap.read()
    if not ok:
        time.sleep(0.05)
        continue
    h, w = fr.shape[:2]
    x0 = (w - h * 4 // 3) // 2
    fr = cv2.resize(fr[:, x0:x0 + h * 4 // 3], (640, 480), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 80])
    try:
        urllib.request.urlopen(urllib.request.Request("https://localhost:8443/frame", data=jpg.tobytes(), method="POST"),
                               timeout=1.0, context=ctx).read()
        n += 1
    except Exception as e:
        print("post failed:", e, flush=True)
        time.sleep(0.3)
    if time.time() - t0 > 5:
        print(f"{n / (time.time() - t0):.1f} fps", flush=True)
        n, t0 = 0, time.time()
    time.sleep(0.06)
