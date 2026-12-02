"""Small synthetic dataset with the same layout as the real one, for testing the pipeline on CPU.

    python tools/make_fake_data.py --out fake_data --n 240
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import CLASSES  # noqa: E402

COUNTS_FRAC = {"NV": .5, "MEL": .18, "BCC": .13, "BKL": .1, "AK": .04, "SCC": .025, "VASC": .0125, "DF": .0125}
COLORS = {"MEL": (40, 30, 30), "NV": (90, 60, 40), "BCC": (170, 110, 120), "AK": (150, 90, 80),
          "BKL": (110, 80, 60), "DF": (130, 90, 100), "VASC": (160, 40, 60), "SCC": (140, 100, 90)}


def draw(rng, cls, w, h):
    skin = np.array([200, 160, 140]) + rng.integers(-20, 20, 3)
    img = np.ones((h, w, 3), np.uint8) * skin.astype(np.uint8)
    img = np.clip(img.astype(int) + rng.integers(-10, 10, (h, w, 3)), 0, 255).astype(np.uint8)
    mask = np.zeros((h, w), np.uint8)
    c = (int(w * rng.uniform(.4, .6)), int(h * rng.uniform(.4, .6)))
    ax = (int(w * rng.uniform(.12, .25)), int(h * rng.uniform(.12, .25)))
    col = np.clip(np.array(COLORS[cls]) + rng.integers(-15, 15, 3), 0, 255).tolist()
    cv2.ellipse(img, c, ax, int(rng.integers(0, 180)), 0, 360, col[::-1], -1)
    cv2.ellipse(mask, c, ax, 0, 0, 360, 255, -1)
    return img, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fake_data")
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    raw = out / "raw"
    dirs = {k: raw / v for k, v in {"img": "ISIC_2019_Training_Input", "s18": "ISIC2018_Task1-2_Training_Input",
                                    "m18": "ISIC2018_Task1_Training_GroundTruth", "art": "artifacts/masks",
                                    "d7": "release_v0/images", "d7m": "release_v0/meta"}.items()}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    labels = []
    for c, f in COUNTS_FRAC.items():
        labels += [c] * max(6, int(round(f * a.n)))
    rng.shuffle(labels)
    gt, meta = [], []
    lesion_counter = 0
    for i, cls in enumerate(labels):
        iid = f"ISIC_{i:07d}"
        w, h = [(600, 450), (1024, 768), (640, 640)][rng.integers(3)]
        img, mask = draw(rng, cls, w, h)
        if rng.random() < 0.3:   # vignetting artifact (and mask file)
            vm = np.zeros((h, w), np.uint8)
            cv2.circle(vm, (w // 2, h // 2), int(min(w, h) * .55), 255, -1)
            vm = 255 - vm
            img[vm > 0] = (img[vm > 0] * 0.2).astype(np.uint8)
            cv2.imwrite(str(dirs["art"] / f"{iid}_mvig.tiff"), vm)
        hm = np.zeros((h, w), np.uint8)
        if rng.random() < 0.4:   # hair/ruler
            cv2.line(hm, (5, h - 20), (w - 5, h - 20), 255, 3)
            img[hm > 0] = 0
        cv2.imwrite(str(dirs["art"] / f"{iid}_hairmask.tiff"), hm)  # hairmask for every image
        if cls in ("SCC", "AK") and rng.random() < 0.5:   # ink correlated with some tail classes
            im = np.zeros((h, w), np.uint8)
            cv2.circle(im, (w // 2, h // 2), int(min(w, h) * .4), 255, 6)
            img[im > 0] = (120, 40, 150)[::-1]
            cv2.imwrite(str(dirs["art"] / f"{iid}_inkmark.tiff"), im)
        cv2.imwrite(str(dirs["img"] / f"{iid}.jpg"), img)
        if i % 3 == 0:  # ISIC 2018 task 1 image+mask for a subset
            cv2.imwrite(str(dirs["s18"] / f"{iid}.jpg"), img)
            cv2.imwrite(str(dirs["m18"] / f"{iid}_segmentation.png"), mask)
        gt.append({"image": iid, **{c: float(c == cls) for c in CLASSES}, "UNK": 0.0})
        r = rng.random()
        if r < 0.15:
            lid = np.nan
        elif r < 0.35 and lesion_counter > 0 and labels[i - 1] == cls:
            lid = f"{['HAM', 'BCN', 'MSK4'][i % 3]}_{lesion_counter - 1:07d}"  # second image of a lesion
        else:
            lid = f"{['HAM', 'BCN', 'MSK4'][i % 3]}_{lesion_counter:07d}"
            lesion_counter += 1
        meta.append({"image": iid, "age_approx": int(rng.integers(20, 80)), "anatom_site_general": "torso",
                     "lesion_id": lid, "sex": ["male", "female"][i % 2]})
    # one exact duplicate image with a different id (tests dedup)
    dup = f"ISIC_{len(labels):07d}"
    cv2.imwrite(str(dirs["img"] / f"{dup}.jpg"), cv2.imread(str(dirs["img"] / "ISIC_0000000.jpg")))
    gt.append({**gt[0], "image": dup}); meta.append({**meta[0], "image": dup, "lesion_id": np.nan})
    pd.DataFrame(gt).to_csv(raw / "ISIC_2019_Training_GroundTruth.csv", index=False)
    pd.DataFrame(meta).to_csv(raw / "ISIC_2019_Training_Metadata.csv", index=False)

    d7 = []
    diag = {"NV": "clark nevus", "MEL": "melanoma (less than 0.76 mm)", "BCC": "basal cell carcinoma",
            "BKL": "seborrheic keratosis", "DF": "dermatofibroma", "VASC": "vascular lesion"}
    for j in range(40):
        cls = list(diag)[j % len(diag)] if j < 36 else None
        img, _ = draw(rng, cls or "NV", 768, 512)
        rel = f"Fake/d{j:03d}.jpg"
        (dirs["d7"] / "Fake").mkdir(exist_ok=True)
        cv2.imwrite(str(dirs["d7"] / rel), img)
        d7.append({"case_num": j, "diagnosis": diag[cls] if cls else "miscellaneous", "derm": rel})
    pd.DataFrame(d7).to_csv(dirs["d7m"] / "meta.csv", index=False)
    print(f"fake data with {len(gt)} images -> {out}")


if __name__ == "__main__":
    main()
