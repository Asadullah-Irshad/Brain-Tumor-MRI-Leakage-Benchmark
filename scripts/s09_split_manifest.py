"""Step 9 - split manifest and patient counts (third revision)

Writes, from the stored fold indices of the grouped cross-validation:
  results/revision3/split_manifest.csv  one row per image: partition, class,
      duplicate/patient group, recovered figshare patient ID (blank when none),
      and the held-out fold of the image for seeds 0, 1 and 2
  tables/patients_per_fold.csv          per seed and fold: held-out images,
      identified patients in the held-out fold, and identified patients shared
      with the training folds (zero by construction)
  results/revision3/patients_summary.json
The fold indices (*_idx.npy) are written by s02_cv.py.

usage: python scripts/s09_split_manifest.py --results results --tables tables
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--tables", default="tables")
    ap.add_argument("--model", default="efficientnet_b0")
    ap.add_argument("--mode", default="two_stage")
    a = ap.parse_args()
    R = a.results
    g = pd.read_csv(os.path.join(R, "groups.csv"))
    tr = pd.read_csv(os.path.join(R, "cv", "grouped", "train_index.csv"))[["rel"]]
    tr = tr.merge(g[["rel", "patient_id"]], on="rel", how="left")
    n = len(tr)
    man = g[["split", "cls", "rel", "group_id", "patient_id"]].copy()
    rows = []
    for seed in (0, 1, 2):
        fold = np.full(n, -1)
        for f in range(5):
            stem = os.path.join(R, "cv", "grouped", f"{a.model}__{a.mode}__s{seed}_f{f}")
            te = np.load(stem + "_idx.npy")
            meta = json.load(open(stem + ".json"))
            assert len(te) == meta["n_test"] and meta["group_overlap_with_test"] == 0
            fold[te] = f
            held = set(tr.patient_id.iloc[te].dropna())
            mask = np.ones(n, bool); mask[te] = False
            train = set(tr.patient_id[mask].dropna())
            rows.append({"seed": seed, "fold": f, "held_out_images": len(te),
                         "held_out_images_with_patient_id": int(tr.patient_id.iloc[te].notna().sum()),
                         "held_out_patients": len(held), "patients_shared_with_training_folds": len(held & train)})
        assert (fold >= 0).all()
        man = man.merge(pd.DataFrame({"rel": tr.rel, f"cv_fold_seed{seed}": fold}), on="rel", how="left")
    os.makedirs(os.path.join(R, "revision3"), exist_ok=True)
    os.makedirs(a.tables, exist_ok=True)
    for s in (0, 1, 2):
        man[f"cv_fold_seed{s}"] = man[f"cv_fold_seed{s}"].astype("Int64")
    man.rename(columns={"split": "partition"}).to_csv(os.path.join(R, "revision3", "split_manifest.csv"), index=False)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.tables, "patients_per_fold.csv"), index=False)
    test = g[g.split == "test"]
    trp, tep = set(tr.patient_id.dropna()), set(test.patient_id.dropna())
    summ = {"training_images": n, "training_patients": len(trp),
            "test_images": len(test), "test_images_with_patient_id": int(test.patient_id.notna().sum()),
            "test_patients": len(tep), "test_patients_also_in_training": len(tep & trp),
            "held_out_patients_min": int(t.held_out_patients.min()), "held_out_patients_max": int(t.held_out_patients.max()),
            "held_out_patients_median": float(t.held_out_patients.median()),
            "held_out_images_min": int(t.held_out_images.min()), "held_out_images_max": int(t.held_out_images.max()),
            "patients_shared_max": int(t.patients_shared_with_training_folds.max())}
    json.dump(summ, open(os.path.join(R, "revision3", "patients_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
