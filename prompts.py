import csv
import hashlib
import json
import math
import random
import shutil
from pathlib import Path

from PIL import Image

DENTEX = Path("data/dentex/training_data")
QUADRANTS = {1: "maxillary right", 2: "maxillary left", 3: "mandibular left", 4: "mandibular right"}
TEETH = {1: "central incisor", 2: "lateral incisor", 3: "canine", 4: "first premolar",
         5: "second premolar", 6: "first molar", 7: "second molar"}
SIZES = {"small": ("1.5-2", "25-35"), "medium": ("3-4", "40-55"), "large": ("5-7", "60-80")}
CAUSES = {3: "deep caries", 1: "caries"}
IMAGES, TWO = 50, 10
FAILED = [
    {"train_107.png", "train_130.png", "train_165.png", "train_28.png", "train_300.png", "train_330.png", "train_337.png",
     "train_401.png", "train_424.png", "train_429.png", "train_451.png", "train_458.png", "train_510.png", "train_53.png",
     "train_531.png", "train_586.png", "train_606.png", "train_621.png", "train_633.png", "train_88.png", "train_97.png"},
    {"train_337.png", "train_451.png", "train_97.png"}, {"train_606.png"}, {"train_97.png"}, {"train_94.png"}, {"train_104.png"},
    {"train_72.png"},
]
REFERENCE = ("train_462.png", (1298, 906, 1698, 1306))


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def number(annotation):
    return 10 * (annotation["category_id_1"] + 1) + annotation["category_id_2"] + 1


def pick(rng, boxes, teeth, count):
    if not teeth:
        return None
    deep = sorted(t for t, cause in teeth.items() if cause == "deep caries")
    first = rng.choice(deep or sorted(teeth))
    far = sorted(t for t in teeth if math.dist(root_tip(t, boxes[t]), root_tip(first, boxes[first])) >= 300)
    return ([first] + far[:1])[:count] if count == 1 or far else None


def lower(teeth, tried=()):
    return {t: cause for t, cause in teeth.items() if t // 10 in (3, 4) and t not in tried}


def root_tip(tooth, box):
    x, y, w, h = box
    upper = tooth // 10 in (1, 2)
    tip_x = x + w / 2
    if tooth % 10 in (6, 7):
        tip_x += 0.22 * w if tooth // 10 in (1, 4) else -0.22 * w
    tip_y = y + 0.08 * h if upper else y + 0.92 * h
    return round(tip_x), round(tip_y)


enum = json.load(open(DENTEX / "quadrant_enumeration/train_quadrant_enumeration.json"))
disease = json.load(open(DENTEX / "quadrant-enumeration-disease/train_quadrant_enumeration_disease.json"))

disease_ids = {md5(DENTEX / "quadrant-enumeration-disease/xrays" / i["file_name"]): i["id"] for i in disease["images"]}
findings = {}
for a in disease["annotations"]:
    findings.setdefault(a["image_id"], {}).setdefault(number(a), set()).add(a["category_id_3"])

candidates = []
for image in enum["images"]:
    key = md5(DENTEX / "quadrant_enumeration/xrays" / image["file_name"])
    found = findings.get(disease_ids.get(key), {})
    if key not in disease_ids or any(2 in codes for codes in found.values()):
        continue
    boxes = {number(a): a["bbox"] for a in enum["annotations"] if a["image_id"] == image["id"]}
    carious = {t: CAUSES[max(found[t] & set(CAUSES))] for t in boxes if t % 10 in TEETH and found.get(t, set()) & set(CAUSES)}
    if carious:
        candidates.append((image["file_name"], boxes, carious))
candidates.sort()

rng = random.Random(0)
chosen = rng.sample(candidates, IMAGES)
lesions = []
for file_name, boxes, carious in chosen:
    deep = sorted(t for t, cause in carious.items() if cause == "deep caries")
    first = rng.choice(deep or sorted(carious))
    far = sorted(t for t in carious if math.dist(root_tip(t, boxes[t]), root_tip(first, boxes[first])) >= 300)
    lesions.append([(file_name, boxes, carious, t) for t in [first] + far[:1]])
pairs = rng.sample([i for i, group in enumerate(lesions) if len(group) == 2], TWO)
lesions = [lesion for i, group in enumerate(lesions) for lesion in group[:2 if i in pairs else 1]]
sizes = [size for size in SIZES for _ in range(len(lesions) // 3)]
rng.shuffle(sizes)

slots = []
for (file_name, boxes, carious, tooth), size in zip(lesions, sizes):
    if slots and slots[-1][0] == file_name:
        slots[-1][3].append((tooth, size))
    else:
        slots.append((file_name, boxes, carious, [(tooth, size)]))

rng = random.Random(1)
used = {slot[0] for slot in slots}
spare = [c for c in rng.sample(candidates, len(candidates)) if c[0] not in used]
tried = {}
for round_failed in FAILED:
    for i, (file_name, boxes, carious, targets) in enumerate(slots):
        if file_name not in round_failed:
            continue
        tried.setdefault(file_name, set()).update(t for t, _ in targets)
        teeth = pick(rng, boxes, lower(carious, tried[file_name]), len(targets))
        while not teeth:
            file_name, boxes, carious = spare.pop(0)
            teeth = pick(rng, boxes, lower(carious), len(targets))
        slots[i] = (file_name, boxes, carious, [(t, size) for t, (_, size) in zip(teeth, targets)])

plain = Path("data/dentex_plain")
shutil.rmtree(plain, ignore_errors=True)
(plain / "images").mkdir(parents=True)
(plain / "labels").mkdir(parents=True)

with open("prompts.csv", "w", newline="") as f:
    rows = csv.writer(f)
    rows.writerow(["image", "tooth", "cause", "name", "size", "mm", "px", "apex_x", "apex_y", "box"])
    for file_name, boxes, carious, tooth, size in [(f, b, c, t, z) for f, b, c, targets in slots for t, z in targets]:
        name = f"{QUADRANTS[tooth // 10]} {TEETH[tooth % 10]}" + (", mesial root" if tooth % 10 in (6, 7) else "")
        rows.writerow([file_name, tooth, carious[tooth], name, size, *SIZES[size], *root_tip(tooth, boxes[tooth]),
                       " ".join(str(round(v)) for v in boxes[tooth])])
        Image.open(DENTEX / "quadrant_enumeration/xrays" / file_name).convert("L").save(plain / "images" / file_name)
        (plain / "labels" / f"{Path(file_name).stem}.txt").write_text("")

reference_file, crop = REFERENCE
Image.open(DENTEX / "quadrant-enumeration-disease/xrays" / reference_file).convert("RGB").crop(crop).save("data/reference.png")
print(len(candidates), "candidates,", len(slots), "images,", sum(len(slot[3]) for slot in slots), "lesions")
