"""Bridge: the XIAO wireless eye (UDP frames) -> an MJPEG stream OpenCV can open.

    python3 brain/eye_mjpeg.py            # then use  --url http://127.0.0.1:8805/video
Frames are upscaled 80x60 -> 160x120 (the size real_body.py / live_demo.py work at).
"""
import sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
from camera import Eye

eye = Eye()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        last = 0
        try:
            while True:
                if eye.n == last or eye.frame is None:
                    time.sleep(0.01); continue
                last = eye.n
                bgr = cv2.cvtColor(eye.frame, cv2.COLOR_RGB2BGR)
                bgr = cv2.resize(bgr, (160, 120), interpolation=cv2.INTER_LINEAR)
                ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                b = jpg.tobytes()
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(b)).encode() + b"\r\n\r\n" + b + b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


ThreadingHTTPServer(("127.0.0.1", 8805), H).serve_forever()
