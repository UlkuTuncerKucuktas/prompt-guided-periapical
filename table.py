import json
from pathlib import Path

import pandas as pd

REGIMES = ["real", "egs", "gpt", "gpt_pasted", "dentex", "ellipse", "bank", "bank_plain", "gpt_bank", "gpt_pasted_37", "dentex_37"]

Path("results").mkdir(exist_ok=True)
runs = pd.DataFrame(json.loads(p.read_text()) for p in Path("runs").glob("*/*/fold*/metrics.json"))
runs.to_csv("results/folds.csv", index=False)

rows = []
for (scenario, regime), group in runs.groupby(["scenario", "regime"]):
    group = group.set_index("fold")
    real = runs[(runs.scenario == scenario) & (runs.regime == "real")].set_index("fold")
    for metric in ["map50", "map", "recall", "held_map50", "held_recall"]:
        values = group[metric]
        base = real[metric].mean()
        rows.append({"scenario": scenario, "metric": metric, "regime": regime, "folds": len(values),
                     "train_images": round(group.train_images.mean()),
                     "mean": round(values.mean(), 3), "min": round(values.min(), 3), "max": round(values.max(), 3),
                     "sd": round(values.std(), 3), "change_%": round(100 * (values.mean() - base) / base, 1),
                     "folds_above_real": int((values > real[metric]).sum())})

table = pd.DataFrame(rows)
table["regime"] = pd.Categorical(table.regime, REGIMES)
table = table.sort_values(["metric", "scenario", "regime"])
table.to_csv("results/table.csv", index=False)
lines = [" | ".join(table.columns), " | ".join("---" for _ in table.columns)]
lines += [" | ".join(map(str, row)) for row in table.itertuples(index=False)]
Path("results/table.md").write_text("".join(f"| {line} |\n" for line in lines))
print(table.to_string(index=False))
