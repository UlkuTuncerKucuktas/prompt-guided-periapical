import json
import random
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from ultralytics import YOLO

DATA = Path(snapshot_download("UlkuTuncerKucuktas/prompt-guided-periapical", repo_type="dataset", ignore_patterns="runs/*"))
SYNTHETIC = {"real": [], "egs": ["egs"], "gpt": ["gpt"], "gpt_pasted": ["gpt_pasted"], "dentex": ["dentex"],
             "ellipse": ["ellipse"], "bank": ["bank"], "bank_plain": ["bank_plain"], "gpt_bank": ["gpt_pasted", "bank"],
             "gpt_pasted_37": ["gpt_pasted"], "dentex_37": ["dentex"]}
SUBSET = set(random.Random(0).sample(sorted(p.stem for p in (DATA / "gpt_pasted/images").glob("*.png")), 37))

scenario, regime, fold = sys.argv[1], sys.argv[2], int(sys.argv[3])
epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 100
run = (Path("runs") / scenario / regime / f"fold{fold}").resolve()
run.mkdir(parents=True, exist_ok=True)

split = DATA / "splits" / scenario
stems = [s for k in range(5) if k != fold for s in (split / f"fold{k}.txt").read_text().split()]
train = [DATA / "real/images" / f"{s}.jpg" for s in stems]
train += [p for name in SYNTHETIC[regime] for p in sorted((DATA / name / "images").glob("*.png"))
          if not regime.endswith("_37") or p.stem in SUBSET]
val = [DATA / "real/images" / f"{s}.jpg" for s in (split / "val.txt").read_text().split()]
held = [DATA / "real/images" / f"{s}.jpg" for s in (split / f"fold{fold}.txt").read_text().split()]
for name, images in (("train", train), ("val", val), ("held", held)):
    (run / f"{name}.txt").write_text("\n".join(map(str, images)) + "\n")
(run / "data.yaml").write_text(f"train: {run / 'train.txt'}\nval: {run / 'val.txt'}\nnames: ['lesion']\n")
(run / "held.yaml").write_text(f"train: {run / 'train.txt'}\nval: {run / 'held.txt'}\nnames: ['lesion']\n")

YOLO("yolo26l.pt").train(
    data=run / "data.yaml", imgsz=1280, epochs=epochs, patience=epochs, batch=8, nbs=8, seed=fold,
    val=False, plots=False, project=run, name="fit", exist_ok=True,
)
model = YOLO(run / "fit/weights/last.pt")
metrics = model.val(data=run / "data.yaml", imgsz=1280, batch=8, plots=False, project=run, name="val", exist_ok=True)
held_metrics = model.val(data=run / "held.yaml", imgsz=1280, batch=8, plots=False, project=run, name="held", exist_ok=True)
result = {"scenario": scenario, "regime": regime, "fold": fold, "train_images": len(train),
          "map50": metrics.box.map50, "map": metrics.box.map, "recall": metrics.box.mr,
          "held_map50": held_metrics.box.map50, "held_recall": held_metrics.box.mr}
(run / "metrics.json").write_text(json.dumps(result, indent=1))
print(result)
