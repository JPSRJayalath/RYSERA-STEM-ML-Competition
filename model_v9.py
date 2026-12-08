import glob
import os
import numpy as np
import pandas as pd

BASE_DIR = "/Volumes/Data/Projects/Python/RYSERA-STEM-ML-Competition"
PATH = f"{BASE_DIR}/datasets"
PRED_DIR = f"{BASE_DIR}/predictions"
os.makedirs(PRED_DIR, exist_ok=True)

test = pd.read_csv(f"{PATH}/test.csv")


def find_latest_sub(tag):
    candidates = []
    for folder in (PRED_DIR, PATH):
        candidates.extend(glob.glob(f"{folder}/submission_{tag}_*.csv"))
    return max(candidates, key=os.path.getmtime) if candidates else None


found = {}
for tag in ("v5", "v6", "v7", "v8"):
    p = find_latest_sub(tag)
    if p:
        vals = pd.read_csv(p).set_index("row_id").loc[test["row_id"], "rentals"].to_numpy(float)
        found[tag] = (p, vals)
        print(f"[FOUND] {tag}: {p}")
    else:
        print(f"[MISS ] {tag}")

keys = list(found.keys())
print("\nPairwise Mean Absolute Difference (rentals):")
for i in range(len(keys)):
    for j in range(i + 1, len(keys)):
        mad = np.mean(np.abs(found[keys[i]][1] - found[keys[j]][1]))
        print(f"  {keys[i]} vs {keys[j]}: {mad:.1f}")


def save_blend(weight_map, filename):
    active = {k: w for k, w in weight_map.items() if k in found}
    total_w = sum(active.values())
    pred = sum((w / total_w) * found[k][1] for k, w in active.items())
    out = pd.DataFrame({
        "row_id": test["row_id"].to_numpy(),
        "rentals": np.rint(np.clip(pred, 0, None)).astype(int),
    })
    out_path = f"{PRED_DIR}/{filename}"
    out.to_csv(out_path, index=False)
    w_str = ", ".join(f"{k}={w/total_w:.2f}" for k, w in active.items())
    print(f"Saved: {out_path} ({w_str})")


save_blend({"v6": 0.40, "v7": 0.15, "v8": 0.45}, "submission_blend_v6_v7_v8.csv")
save_blend({"v5": 0.15, "v6": 0.35, "v7": 0.15, "v8": 0.35}, "submission_blend_v5_v6_v7_v8.csv")