import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

from label import grey, lesion_field, lesion_mask, shift

DATA = Path("data")


def fresh(name):
    folder = DATA / name
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "images").mkdir(parents=True)
    (folder / "labels").mkdir(parents=True)
    return folder


def ellipse():
    out = fresh("ellipse")
    attempts = {}
    for row in csv.DictReader(open("review/review.csv")):
        attempts.setdefault(row["attempt"], []).append(row)
    for attempt, rows in attempts.items():
        decisions = {row["decision"] for row in rows}
        if not decisions <= {"accept", "fix", "none"} or not decisions & {"accept", "fix"}:
            continue
        image = rows[0]["image"]
        healthy = cv2.imread(str(DATA / "dentex_plain/images" / image), cv2.IMREAD_GRAYSCALE)
        edited = cv2.imread(str(DATA / "gpt/raw" / attempt), cv2.IMREAD_GRAYSCALE)
        height, width = edited.shape
        dx, dy = shift(healthy, edited)
        back = cv2.warpAffine(edited, np.float32([[1, 0, -dx], [0, 1, -dy]]), (width, height), borderMode=cv2.BORDER_REPLICATE)
        merged = healthy.astype(np.float32)
        for row in rows:
            if row["decision"] in ("accept", "fix"):
                x, y, w, h = map(int, row["box"].split())
                box = (round(x - dx), round(y - dy), w, h)
                mask = lesion_mask(healthy.shape, box)
                inside = np.s_[box[1]:box[1] + h, box[0]:box[0] + w]
                merged += mask * lesion_field(healthy, back, box)[inside].mean() / mask[inside].mean()
        cv2.imwrite(str(out / "images" / image), grey(merged.clip(0, 255).round().astype(np.uint8)))
        shutil.copy(DATA / "gpt_pasted/labels" / f"{Path(image).stem}.txt", out / "labels")
    print(len(list((out / "images").glob("*.png"))), "ellipse images")


ellipse()
