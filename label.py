import csv
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

SPAN = {"small": 35, "medium": 55, "large": 80}
BANDS = {"small": (25, 50), "medium": (45, 80), "large": (70, 115)}
GREY = (121, 50)


def _roi(healthy, edited, apex):
    (dx, dy), response = cv2.phaseCorrelate(healthy.astype('f'), edited.astype('f'))
    if not np.isfinite([dx, dy, response]).all() or max(abs(dx), abs(dy)) > 40 or response < .04:
        return None
    center = np.array(apex, float) + (dx, dy)
    x, y = np.maximum(0, np.rint(center).astype(int) - 270)
    b = edited[y:y+540, x:x+540].astype('f')
    if min(b.shape) < 32:
        return None
    transform = np.float32([[1, 0, dx-x], [0, 1, dy-y]])
    a = cv2.warpAffine(healthy, transform, b.shape[::-1], flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE).astype('f')
    return a, b, np.array([x, y]), center - (x, y), response


def _proposals(maps, center, span):
    boxes = set()
    for field in maps:
        low, high = np.percentile(field, [15, 99.95])
        for level in np.arange(low, high, max(2., (high-low)/55)):
            _, _, stats, _ = cv2.connectedComponentsWithStats((field > level).astype('uint8'))
            x, y, w, h, area = stats[1:].T
            dist = np.hypot(x+w/2-center[0], y+h/2-center[1])
            diam = np.sqrt(w*h)
            keep = ((dist < 200) & (np.minimum(w,h) >= 14) & (diam > span*.34)
                    & (diam < span*2.2) & (area >= .32*w*h) & (np.maximum(w,h) < 2.6*np.minimum(w,h))
                    & (x > 0) & (y > 0) & (x+w < field.shape[1]) & (y+h < field.shape[0]))
            boxes.update(map(tuple, stats[1:][keep, :4]))
    return np.array(sorted(boxes), dtype=int)


def _rays(field, boxes, radii):
    x, y, w, h = boxes.T[:, :, None, None]
    t = 2*np.pi*np.arange(32)/32
    r = np.array(radii)[None, :, None]
    xx = np.rint(x + (w-1)/2 + w/2*r*np.cos(t)).astype(int)
    yy = np.rint(y + (h-1)/2 + h/2*r*np.sin(t)).astype(int)
    return field[yy.clip(0,field.shape[0]-1), xx.clip(0,field.shape[1]-1)]


def _strength(field, boxes):
    values = _rays(field, boxes, [.35, .68, .85, 1.15, 1.35, 1.6])
    contrast = np.mean(values[:, :3], 1) - np.mean(values[:, 3:], 1)
    edge = values[:, 2] - values[:, 3]
    return .6*np.median(contrast,1) + .4*np.median(edge,1), contrast


def lesion_box(healthy, edited, apex, size):
    span = SPAN[size]
    roi = _roi(healthy, edited, apex)
    if roi is None:
        return None, "check:registration"
    a, b, offset, center, response = roi
    def blur(im):
        return cv2.GaussianBlur(im, (0, 0), max(2., span*.04))

    delta = blur(a-b)
    delta -= np.median(delta)
    noise = 1.4826*float(np.median(np.abs(delta)))
    if delta.max() < 5:
        return None, "check:no change"
    dark = -blur(b)
    boxes = _proposals([delta, dark, .5*(dark+delta)], center, span)
    if len(boxes)==0:
        return None, "check:no regions"
    x, y, w, h = boxes.T
    dist = np.hypot(x+w/2-center[0],y+h/2-center[1])
    diam = np.sqrt(w*h)
    change, dc = _strength(delta, boxes)
    appearance, _ = _strength(dark, boxes)
    mix = np.clip((noise-1)/9, 0, .55)
    gate = np.clip(change / max(8., noise * 1.5), 0, 1)
    prior = np.exp(-.35*(dist/160)**2 - .50*np.log(diam/span)**2 - .30*np.log(w/h)**2)
    score = prior*((1-mix)*change + mix*gate*appearance)
    j = np.argmax(score)
    rivals = np.hypot(x+w/2-x[j]-w[j]/2,y+h/2-y[j]-h[j]/2) > .65*(diam+diam[j])
    runner = score[rivals].max(initial=0)
    if change[j] < max(4., noise*.65) or score[j] < max(5., noise*.9):
        return None, 'check:weak'
    flags = []
    if change[j] < max(10., noise*2) or (dc[j]>5).mean() < .6:
        flags.append('weak')
    if runner >= .73*score[j]:
        flags.append('rival')
    if dist[j] > max(45, span*.65):
        flags.append('offset')
    lo, hi = BANDS[size]
    if not lo <= round(diam[j]) <= hi:
        flags.append('scale')
    if response < .2:
        flags.append('shift')
    x,y,w,h = boxes[j]
    nearby = a[max(y-12,0):y+h+12, max(x-12,0):x+w+12]
    if (nearby > 210).sum() > 100 and np.median(nearby) < 150:
        flags.append('bright')
    box = tuple(map(int, (x+offset[0], y+offset[1], w, h)))
    return box, ('check:'+','.join(flags) if flags else 'routine')


def shift(healthy, edited):
    (dx, dy), _ = cv2.phaseCorrelate(healthy.astype("f"), edited.astype("f"))
    return dx, dy


def overlay(healthy, edited, box, apex, caption):
    x0, y0 = max(apex[0] - 320, 0), max(apex[1] - 320, 0)
    crops = [cv2.cvtColor(image[y0:y0 + 640, x0:x0 + 640], cv2.COLOR_GRAY2BGR) for image in (healthy, edited)]
    ax, ay = apex[0] - x0, apex[1] - y0
    cv2.drawMarker(crops[0], (ax, ay), (0, 220, 0), cv2.MARKER_CROSS, 20, 1)
    if box:
        x, y, w, h = box
        cv2.rectangle(crops[1], (x - x0 - 1, y - y0 - 1), (x - x0 + w + 1, y - y0 + h + 1), (0, 0, 255), 2)
    panel = np.hstack(crops)
    bar = np.zeros((28, panel.shape[1], 3), np.uint8)
    cv2.putText(bar, caption, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack([bar, panel])


def lesion_mask(shape, box):
    x, y, w, h = box
    mask = np.zeros(shape, np.float32)
    cv2.ellipse(mask, (round(x + w / 2), round(y + h / 2)), (max(round(.58 * w), 4), max(round(.58 * h), 4)), 0, 0, 360, 1., -1)
    return cv2.GaussianBlur(mask, (0, 0), max(3., .2 * min(w, h)))


def lesion_field(healthy, back, box):
    height, width = healthy.shape
    x, y, w, h = box
    margin = max(w, h) // 2
    inner = np.zeros((height, width), bool)
    inner[max(y, 0):min(y + h, height), max(x, 0):min(x + w, width)] = True
    outer = np.zeros((height, width), bool)
    outer[max(y - margin, 0):min(y + h + margin, height), max(x - margin, 0):min(x + w + margin, width)] = True
    bias = float(np.median(back[outer & ~inner].astype(np.float32) - healthy[outer & ~inner].astype(np.float32)))
    low_diff = (cv2.GaussianBlur(back.astype(np.float32) - bias, (0, 0), 3.)
                - cv2.GaussianBlur(healthy.astype(np.float32), (0, 0), 3.))
    return lesion_mask(healthy.shape, box) * low_diff


def paste_back(healthy, back, box):
    return (healthy.astype(np.float32) + lesion_field(healthy, back, box)).clip(0, 255).round().astype(np.uint8)


def grey(image):
    mean, std = GREY
    body = image[image > 5]
    return ((image.astype(np.float32) - body.mean()) / body.std() * std + mean).clip(0, 255).round().astype(np.uint8)


def propose():
    prompts = {}
    for row in csv.DictReader(open("prompts.csv")):
        prompts.setdefault(row["image"], []).append(row)
    review = Path("review")
    review.mkdir(parents=True, exist_ok=True)
    sheet = review / "review.csv"
    decided = {}
    for row in csv.DictReader(open(sheet)) if sheet.exists() else []:
        decided.setdefault(row["attempt"], []).append(row)
    decided = {attempt: rows for attempt, rows in decided.items() if any(row["decision"] for row in rows)}
    rows = []
    for attempt in sorted(Path("data/gpt/raw").glob("*.png")):
        if attempt.name in decided:
            rows += decided[attempt.name]
            continue
        image = attempt.name.rsplit("_s", 1)[0] + ".png"
        healthy = cv2.imread(str(Path("data/dentex_plain/images") / image), cv2.IMREAD_GRAYSCALE)
        edited = cv2.imread(str(attempt), cv2.IMREAD_GRAYSCALE)
        for row in prompts[image]:
            apex = (int(row["apex_x"]), int(row["apex_y"]))
            box, flag = lesion_box(healthy, edited, apex, row["size"])
            size_text = f"{box[2]}x{box[3]}" if box else "none"
            caption = f"{attempt.name} | tooth #{row['tooth']} ({row['size']}) | box {size_text} | {flag}"
            cv2.imwrite(str(review / f"{attempt.stem}_{row['tooth']}.jpg"), overlay(healthy, edited, box, apex, caption))
            rows.append({"attempt": attempt.name, "image": image, "tooth": row["tooth"], "size": row["size"],
                         "box": " ".join(map(str, box)) if box else "", "flag": flag,
                         "decision": "", "realism": "", "note": ""})
    with open(sheet, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(sheet, len(rows), "lesions")


def yolo(box, width, height):
    x, y, w, h = box
    x0, y0 = max(0, min(width, x)), max(0, min(height, y))
    x1, y1 = max(0, min(width, x + w)), max(0, min(height, y + h))
    bw, bh = x1 - x0, y1 - y0
    return f"0 {(x0 + bw / 2) / width:.6f} {(y0 + bh / 2) / height:.6f} {bw / width:.6f} {bh / height:.6f}\n"


def keep():
    folders = [Path("data") / name for name in ("gpt", "gpt_pasted", "dentex")]
    for folder in folders:
        shutil.rmtree(folder / "images", ignore_errors=True)
        shutil.rmtree(folder / "labels", ignore_errors=True)
        (folder / "images").mkdir(parents=True)
        (folder / "labels").mkdir(parents=True)
    whole, pasted, plain = folders
    attempts = {}
    for row in csv.DictReader(open("review/review.csv")):
        attempts.setdefault(row["attempt"], []).append(row)
    for attempt, rows in attempts.items():
        decisions = {row["decision"] for row in rows}
        if not decisions <= {"accept", "fix", "none"} or not decisions & {"accept", "fix"}:
            continue
        image = rows[0]["image"]
        healthy = cv2.imread(str(Path("data/dentex_plain/images") / image), cv2.IMREAD_GRAYSCALE)
        edited = cv2.imread(str(Path("data/gpt/raw") / attempt), cv2.IMREAD_GRAYSCALE)
        height, width = edited.shape
        boxes = [tuple(map(int, row["box"].split())) for row in rows if row["decision"] in ("accept", "fix")]
        dx, dy = shift(healthy, edited)
        back = cv2.warpAffine(edited, np.float32([[1, 0, -dx], [0, 1, -dy]]), (width, height), borderMode=cv2.BORDER_REPLICATE)
        shifted = [(round(x - dx), round(y - dy), w, h) for x, y, w, h in boxes]
        merged = healthy
        for box in shifted:
            merged = paste_back(merged, back, box)
        stem = Path(image).stem
        cv2.imwrite(str(whole / "images" / image), grey(back))
        (whole / "labels" / f"{stem}.txt").write_text("".join(yolo(box, width, height) for box in shifted))
        cv2.imwrite(str(pasted / "images" / image), grey(merged))
        (pasted / "labels" / f"{stem}.txt").write_text("".join(yolo(box, width, height) for box in shifted))
        cv2.imwrite(str(plain / "images" / image), grey(healthy))
        (plain / "labels" / f"{stem}.txt").write_text("")
    print(len(list((whole / "images").glob("*.png"))), "kept")


if __name__ == "__main__":
    {"propose": propose, "keep": keep}[sys.argv[1]]()
