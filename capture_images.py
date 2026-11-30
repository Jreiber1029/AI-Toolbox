#!/home/jasonreiber/ultralytics-env/bin/python
"""Take reference photos for KOMA's image database in a browser, and check recognition live.

  ./capture_images.py --rotate 180          then open http://localhost:8091

- "Save Q4 photo" (Space) saves only the area inside the green box, so hold Q4 in the box.
- "Save background" (B) saves the whole frame: take these WITHOUT Q4 in view
  (you, empty hands, other tools, the ID card, the room).
- "Rebuild" fingerprints everything; the page then shows what the recognizer sees, live.

Uses the same camera settings as KOMA (640x480), so stop KOMA first: only one program
can open the camera.
"""
import argparse
import contextlib
import glob
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import cv2

import image_db

ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}

PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>KOMA image database</title>
<style>body{font-family:sans-serif;background:#111;color:#eee;margin:16px}img{max-width:100%;border:1px solid #444}
button{font-size:18px;padding:10px 16px;margin:6px 6px 6px 0;border:0;border-radius:6px;cursor:pointer}
.obj{background:#2e7d32;color:#fff}.bg{background:#555;color:#fff}.build{background:#1565c0;color:#fff}
#live{font-size:22px;margin:8px 0}pre{background:#222;padding:8px;white-space:pre-wrap}</style>
<h2>KOMA image database: NAME</h2>
<img src="/stream"><div id="live"></div>
<button class="obj" onclick="save('object')">Save NAME photo (Space)</button>
<button class="bg" onclick="save('background')">Save background (B)</button>
<button class="build" onclick="build()">Rebuild database</button>
<div id="counts"></div><pre id="log">Hold NAME inside the green box and press Space. Vary angle, distance, hand and lighting.</pre>
<script>
const log=t=>document.getElementById('log').textContent=t;
async function save(kind){const r=await (await fetch('/save?kind='+kind)).json();log('Saved '+r.path)}
async function build(){log('Building...');log(await (await fetch('/build')).text())}
document.onkeydown=e=>{if(e.code=='Space'){e.preventDefault();save('object')}if(e.key=='b')save('background')};
setInterval(async()=>{const s=await (await fetch('/status')).json();
 document.getElementById('counts').textContent=`NAME photos: ${s.object}   background frames: ${s.background}`;
 document.getElementById('live').textContent=s.live},500);
</script>"""


def find_usb_camera():
    """Same lookup as run_koma_usb.sh: the stable /dev/v4l/by-id name of the USB camera."""
    for dev in sorted(glob.glob("/dev/v4l/by-id/usb-*-video-index0")):
        real = os.path.realpath(dev)
        return int(real.removeprefix("/dev/video")) if real.removeprefix("/dev/video").isdigit() else real
    raise SystemExit("No USB camera found; pass --camera N (see: v4l2-ctl --list-devices).")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="Q4", help="object being photographed (folder in image_db/, and what KOMA calls it)")
    p.add_argument("--camera", help="V4L2 index or path (default: the USB camera)")
    p.add_argument("--rotate", type=int, choices=sorted(ROTATIONS), default=0, help="same as KOMA's --rotate")
    p.add_argument("--port", type=int, default=8091)
    args = p.parse_args()

    source = find_usb_camera() if args.camera is None else (int(args.camera) if args.camera.isdigit() else args.camera)
    camera = cv2.VideoCapture(source)  # KOMA's normal 640x480 mode
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not camera.isOpened():
        raise SystemExit(f"Could not open camera {source}; is KOMA still running?")
    folders = {"object": image_db.DB / args.name, "background": image_db.DB / "background"}
    for f in folders.values():
        f.mkdir(parents=True, exist_ok=True)

    state = {"frame": None, "live": "", "recognizer": None}
    lock = threading.Lock()

    def load_recognizer():
        if image_db.EMBEDDINGS.exists():
            state["recognizer"] = image_db.Recognizer()

    def read_camera():
        while True:
            ok, frame = camera.read()
            if not ok:
                state["live"] = "Camera read failed."
                return
            if args.rotate:
                frame = cv2.rotate(frame, ROTATIONS[args.rotate])
            with lock:
                state["frame"] = frame

    def recognize_live():
        while True:
            time.sleep(0.5)
            rec, frame = state["recognizer"], state["frame"]
            if rec is None or frame is None:
                state["live"] = "No database yet: save photos, then Rebuild."
                continue
            scores = rec.scores(frame)
            hit = rec.recognize(frame)
            detail = ", ".join(f"{n} {s:.2f} (lead {l:+.2f})" for n, (s, l) in scores.items())
            state["live"] = (f"KOMA would see: {hit[0] if hit else 'nothing'}   [{detail}; "
                             f"needs >= {rec.threshold:.2f}, lead >= {rec.margin:+.2f}]")

    def count(kind):
        return len(list(folders[kind].glob("*.jpg")))

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, kind="application/json"):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                return self.reply(PAGE.replace("NAME", args.name), "text/html")
            if self.path == "/status":
                return self.reply(json.dumps({"object": count("object"), "background": count("background"),
                                              "live": state["live"]}))
            if self.path.startswith("/save?kind="):
                kind = self.path.split("=", 1)[1]
                with lock:
                    frame = state["frame"].copy()
                if kind == "object":
                    x1, y1, x2, y2 = image_db.guide_box(frame)
                    frame = frame[y1:y2, x1:x2]
                path = folders[kind] / time.strftime("%Y%m%d-%H%M%S.jpg")
                path = path.with_stem(f"{path.stem}-{count(kind):03d}")
                cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                return self.reply(json.dumps({"path": str(path.relative_to(image_db.ROOT))}))
            if self.path == "/build":
                out = io.StringIO()
                try:
                    with contextlib.redirect_stdout(out):
                        image_db.build(SimpleNamespace(threshold=None))
                    load_recognizer()
                except SystemExit as e:
                    out.write(str(e))
                return self.reply(out.getvalue(), "text/plain")
            if self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with lock:
                            frame = None if state["frame"] is None else state["frame"].copy()
                        if frame is not None:
                            x1, y1, x2, y2 = image_db.guide_box(frame)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                            jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                        time.sleep(0.08)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            self.send_error(404)

        def log_message(self, *_):
            pass

    load_recognizer()
    threading.Thread(target=read_camera, daemon=True).start()
    threading.Thread(target=recognize_live, daemon=True).start()
    print(f"Open http://localhost:{args.port}  (or http://<jetson-ip>:{args.port}). Ctrl+C to stop.", flush=True)
    try:
        ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()


if __name__ == "__main__":
    main()
