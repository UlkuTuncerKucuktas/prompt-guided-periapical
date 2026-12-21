import csv
import hashlib
import json
import math
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from label import grey, lesion_field, shift, yolo

DENTEX = Path("data/dentex/training_data")
OUT = Path("data/bank")
PLAIN = Path("data/bank_plain")
IMAGES = 50
SIZES = {"compact": (28, 38), "large": (42, 56)}
LESIONS = (2, 3)
UPPER = 0.25


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def number(annotation):
    return 10 * (annotation["category_id_1"] + 1) + annotation["category_id_2"] + 1


def upper(tooth):
    return tooth // 10 in (1, 2)


def root_tip(tooth, outline):
    points = np.array(outline[0], np.float32).reshape(-1, 2)
    points = points[points[:, 1].argsort()]
    crown, tip = points[:2].mean(0), points[-2:].mean(0)
    if upper(tooth):
        crown, tip = tip, crown
    return tip + 0.06 * (crown - tip)


used = {row["image"] for row in csv.DictReader(open("prompts.csv"))}
attempts = {}
for row in csv.DictReader(open("review/review.csv")):
    attempts.setdefault(row["attempt"], []).append(row)

patches = []
for attempt, rows in attempts.items():
    if {row["decision"] for row in rows} != {"accept"}:
        continue
    image = rows[0]["image"]
    healthy = cv2.imread(f"data/dentex_plain/images/{image}", cv2.IMREAD_GRAYSCALE)
    edited = cv2.imread(f"data/gpt/raw/{attempt}", cv2.IMREAD_GRAYSCALE)
    dx, dy = shift(healthy, edited)
    back = cv2.warpAffine(edited, np.float32([[1, 0, -dx], [0, 1, -dy]]), healthy.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
    for row in rows:
        x, y, w, h = map(int, row["box"].split())
        x, y = round(x - dx), round(y - dy)
        field = lesion_field(healthy, back, (x, y, w, h))
        margin = max(w, h)
        x0, y0 = max(x - margin, 0), max(y - margin, 0)
        patch = np.minimum(field, 0)[y0:y + h + margin, x0:x + w + margin]
        centre, size = (x + w / 2 - x0, y + h / 2 - y0), (w, h)
        patches.append((patch, centre, size))

enum = json.load(open(DENTEX / "quadrant_enumeration/train_quadrant_enumeration.json"))
disease = json.load(open(DENTEX / "quadrant-enumeration-disease/train_quadrant_enumeration_disease.json"))
disease_ids = {md5(DENTEX / "quadrant-enumeration-disease/xrays" / i["file_name"]): i["id"] for i in disease["images"]}
with_lesion = {a["image_id"] for a in disease["annotations"] if a["category_id_3"] == 2}
bases = []
for base in enum["images"]:
    key = disease_ids.get(md5(DENTEX / "quadrant_enumeration/xrays" / base["file_name"]))
    if key is not None and key not in with_lesion and base["file_name"] not in used:
        bases.append(base)

rng = random.Random(0)
for folder in (OUT, PLAIN):
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "images").mkdir(parents=True)
    (folder / "labels").mkdir(parents=True)
sizes = [size for size in SIZES for _ in range(IMAGES * max(LESIONS) // 2)]
rng.shuffle(sizes)
lesions = 0
for base in rng.sample(bases, IMAGES):
    image = cv2.imread(str(DENTEX / "quadrant_enumeration/xrays" / base["file_name"]), cv2.IMREAD_GRAYSCALE)
    cv2.imwrite(str(PLAIN / "images" / base["file_name"]), grey(image))
    (PLAIN / "labels" / f"{Path(base['file_name']).stem}.txt").write_text("")
    image = image.astype(np.float32)
    height, width = image.shape
    boxes = {number(a): a["segmentation"] for a in enum["annotations"] if a["image_id"] == base["id"]}
    chosen, labels = [], []
    for _ in range(rng.choice(LESIONS)):
        jaw = (1, 2) if rng.random() < UPPER else (3, 4)
        options = sorted(t for t in boxes if t // 10 in jaw and t % 10 in (4, 5, 6, 7)
                         and all(math.dist(root_tip(t, boxes[t]), root_tip(c, boxes[c])) >= 300 for c in chosen))
        if not options:
            continue
        tooth = rng.choice(options)
        chosen.append(tooth)
        patch, (px, py), (bw, bh) = rng.choice(patches)
        low, high = SIZES[sizes.pop()]
        scale = rng.uniform(low, high) * width / 1280 / math.sqrt(bw * bh)
        patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        px, py, bw, bh = (v * scale for v in (px, py, bw, bh))
        ax, ay = root_tip(tooth, boxes[tooth])
        cx, cy = ax, ay
        if upper(tooth):
            patch, py = patch[::-1], len(patch) - 1 - py
        x0, y0 = round(cx - px), round(cy - py)
        cut = patch[max(-y0, 0):height - y0, max(-x0, 0):width - x0]
        image[max(y0, 0):max(y0, 0) + cut.shape[0], max(x0, 0):max(x0, 0) + cut.shape[1]] += cut
        labels.append(yolo((round(cx - bw / 2), round(cy - bh / 2), round(bw), round(bh)), width, height))
    cv2.imwrite(str(OUT / "images" / base["file_name"]), grey(image.clip(0, 255).astype(np.uint8)))
    (OUT / "labels" / f"{Path(base['file_name']).stem}.txt").write_text("".join(labels))
    lesions += len(labels)
print(len(patches), "patches,", len(bases), "bases,", IMAGES, "images,", lesions, "lesions")
