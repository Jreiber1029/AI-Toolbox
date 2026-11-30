#!/home/jasonreiber/ultralytics-env/bin/python
"""Recognise KOMA's own devices (Q4, ...) from reference photos, with no training.

image_db/<Name>/*.jpg     close-up photos of one object (the name is what KOMA calls it)
image_db/background/*.jpg full camera frames that do NOT show any of the objects

DINOv2-small (image_db/model/model_quantized.onnx) turns each picture into a 384-number
fingerprint. A camera frame is cut into overlapping crops, and an object is recognised when
a crop is close to that object's photos and clearly closer to them than to the background.

  ./image_db.py build                 fingerprint all photos -> image_db/embeddings.npz
  ./image_db.py test photo.jpg ...    show what the recognizer makes of saved frames
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DB = ROOT / "image_db"
MODEL = DB / "model/model_quantized.onnx"  # int8: ~4x faster than fp32 on the CPU, same fingerprints
EMBEDDINGS = DB / "embeddings.npz"
SIZE = 168  # crop size fed to DINOv2 (multiple of its 14-pixel patches); 224 is sharper but 2x slower
BOX = 320   # side of the guide box in a 640x480 frame; object photos are taken inside it
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
DEFAULT_THRESHOLD = 0.55  # min similarity to an object's photos; `build` suggests a value for your photos
DEFAULT_MARGIN = 0.05     # how much closer to the object than to the background


def guide_box(frame):
    """(x1, y1, x2, y2) of the centred square the capture page draws, scaled to this frame."""
    h, w = frame.shape[:2]
    side = round(BOX * w / 640)
    x1, y1 = (w - side) // 2, (h - side) // 2
    return x1, y1, x1 + side, y1 + side


def grid_crops(frame):
    """Overlapping square crops covering the frame, so a held object fills at least one of them."""
    h, w = frame.shape[:2]
    side = round(BOX * w / 640)
    xs = np.linspace(0, w - side, 3).astype(int)
    ys = np.linspace(0, h - side, 2).astype(int)
    crops = [frame[y:y + side, x:x + side] for y in ys for x in xs]
    big = min(h, w)  # plus one large centre square for objects held close to the camera
    x, y = (w - big) // 2, (h - big) // 2
    return crops + [frame[y:y + big, x:x + big]]


class Embedder:
    def __init__(self, threads=4):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.log_severity_level = 3  # hide the harmless GPU-discovery warning
        self.session = ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])

    def __call__(self, images):
        """BGR images -> (n, 384) unit-length fingerprints (DINOv2's CLS token)."""
        batch = np.stack([(cv2.cvtColor(cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA),
                                        cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - MEAN) / STD
                          for im in images]).transpose(0, 3, 1, 2)
        cls = self.session.run(None, {"pixel_values": batch})[0][:, 0]
        return cls / np.linalg.norm(cls, axis=1, keepdims=True)


class Recognizer:
    """Loads image_db/embeddings.npz; recognize(frame) -> (name, similarity) or None."""

    def __init__(self, threshold=None, margin=DEFAULT_MARGIN):
        data = np.load(EMBEDDINGS)
        self.background = data["background"]
        self.objects = {k: data[k] for k in data.files if k not in ("background", "threshold")}
        self.threshold = float(data["threshold"]) if threshold is None else threshold
        self.margin = margin
        self.embed = Embedder()

    def scores(self, frame):
        """{name: (best similarity, its lead over the background)} across the frame's crops."""
        crops = self.embed(grid_crops(frame))
        background = (crops @ self.background.T).max(axis=1) if len(self.background) else np.zeros(len(crops))
        out = {}
        for name, refs in self.objects.items():
            sim = (crops @ refs.T).max(axis=1)
            best = int(np.argmax(sim - background))  # the crop that looks most like the object, not the room
            out[name] = (float(sim[best]), float(sim[best] - background[best]))
        return out

    def recognize(self, frame):
        hits = [(sim, name) for name, (sim, lead) in self.scores(frame).items()
                if sim >= self.threshold and lead >= self.margin]
        return (max(hits)[1], max(hits)[0]) if hits else None


def load_images(folder):
    return [(p, cv2.imread(str(p))) for p in sorted(folder.glob("*.jpg"))]


def build(args):
    embed = Embedder()
    folders = [d for d in sorted(DB.iterdir()) if d.is_dir() and d.name not in ("model", "background")]
    background = [im for _, im in load_images(DB / "background")] if (DB / "background").is_dir() else []
    # Background frames are cut into the same crops as a live frame, so walls, faces and
    # empty hands all have something to match that isn't an object.
    bg = embed([c for im in background for c in grid_crops(im)]) if background else np.zeros((0, 384), np.float32)
    arrays, report = {"background": bg}, []
    for d in folders:
        photos = [im for _, im in load_images(d)]
        if not photos:
            continue
        # Each photo plus a mirrored copy: the object may be held either way round.
        arrays[d.name] = embed(photos + [cv2.flip(im, 1) for im in photos])
        print(f"{d.name}: {len(photos)} photos")
    if len(arrays) == 1:
        sys.exit(f"No object photos found in {DB}/<Name>/ - take some with capture_images.py first.")
    print(f"background: {len(background)} frames ({len(bg)} crops)")
    # Suggest a threshold: each object photo vs the OTHER photos of it (how alike real sightings
    # are), against the best match any background crop finds (what must not count).
    for name, refs in arrays.items():
        if name == "background":
            continue
        n = len(refs) // 2
        sims = refs[:n] @ refs[:n].T
        np.fill_diagonal(sims, -1)
        same = sims.max(axis=1) if n > 1 else np.array([1.0])
        worst_bg = float((bg @ refs.T).max()) if len(bg) else 0.0
        report.append((name, float(np.percentile(same, 10)), worst_bg))
        print(f"  {name}: photos match each other at >= {np.percentile(same, 10):.2f} (90% of them); "
              f"best background crop reaches {worst_bg:.2f}")
    low = min(r[1] for r in report)
    high = max(r[2] for r in report)
    threshold = round((low + high) / 2, 2) if len(bg) else DEFAULT_THRESHOLD
    if len(bg) and low <= high:
        print("  Warning: some background crops look as much like an object as its own photos do. "
              "Add more varied object photos, or remove background frames that show the object.")
    if not len(bg):
        print("  No background frames yet: take some (the scene without the object) so false matches can be ruled out.")
    arrays["threshold"] = np.array(threshold if args.threshold is None else args.threshold)
    np.savez(EMBEDDINGS, **arrays)
    print(f"Saved {EMBEDDINGS} (threshold {float(arrays['threshold']):.2f})")


def test(args):
    rec = Recognizer(threshold=args.threshold)
    for path in args.images:
        frame = cv2.imread(str(path))
        started = time.monotonic()
        scores = rec.scores(frame)
        result = rec.recognize(frame)
        detail = ", ".join(f"{n} {s:.2f} (lead {l:+.2f})" for n, (s, l) in scores.items())
        print(f"{path.name}: {result[0] if result else 'nothing'}  [{detail}]  "
              f"{time.monotonic() - started:.2f}s, threshold {rec.threshold:.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="fingerprint the photos in image_db/")
    b.add_argument("--threshold", type=float, help="override the suggested similarity threshold")
    t = sub.add_parser("test", help="run the recognizer on saved frames")
    t.add_argument("images", nargs="+", type=Path)
    t.add_argument("--threshold", type=float, help="try a different threshold without rebuilding")
    args = p.parse_args()
    {"build": build, "test": test}[args.command](args)


if __name__ == "__main__":
    main()
