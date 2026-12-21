import hashlib
import random
import shutil
from pathlib import Path

DATA = Path("data")
OLD_VAL = {
    "small": "drive/x/yolo_data_real/content/yolo_data/images/val",
    "medium": "drive/x/yolo_medium/content/yolo_data/images/val",
    "large": "drive/x/yolo_data_large/content/yolo_data_large/images/val",
}


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


(DATA / "real/images").mkdir(parents=True, exist_ok=True)
(DATA / "real/labels").mkdir(parents=True, exist_ok=True)
names = {}
for image in (DATA / "supp/x").glob("Data*/part*/*.jpg"):
    shutil.copy(image, DATA / "real/images" / image.name)
    shutil.copy(DATA / "supp/x/Labels/labels/val" / f"{image.stem}.txt", DATA / "real/labels")
    names[md5(image)] = image.stem

shutil.copytree(DATA / "drive/x/yolo_data_synthetic/dataset", DATA / "egs", dirs_exist_ok=True)

for scenario, folder in OLD_VAL.items():
    val = {names[md5(p)] for p in (DATA / folder).glob("*.jpg") if md5(p) in names}
    pool = sorted(set(names.values()) - val, key=int)
    random.Random(0).shuffle(pool)
    out = DATA / "splits" / scenario
    out.mkdir(parents=True, exist_ok=True)
    (out / "val.txt").write_text("\n".join(sorted(val, key=int)) + "\n")
    for k in range(5):
        (out / f"fold{k}.txt").write_text("\n".join(sorted(pool[k::5], key=int)) + "\n")
    print(scenario, "val", len(val), "pool", len(pool))
