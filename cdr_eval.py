import os, csv
import numpy as np
from PIL import Image

def vertical_diameter(mask_hw: np.ndarray):
    # mask_hw: HxW boolean
    rows = mask_hw.any(axis=1)
    idx = np.where(rows)[0]
    if idx.size == 0:
        return None
    return int(idx[-1] - idx[0] + 1)

def vcdr_from_masks(cup_hw: np.ndarray, disc_hw: np.ndarray):
    # cup/disc: HxW boolean
    cup = cup_hw & disc_hw  # enforce containment
    disc_h = vertical_diameter(disc_hw)
    if disc_h is None or disc_h == 0:
        return None
    cup_h = vertical_diameter(cup)
    if cup_h is None:
        return 0.0
    return float(cup_h / disc_h)

def main():
    # set these to your REFUGE2 val folders
    val_img_dir  = "/Users/matthewlee/.cache/kagglehub/datasets/victorlemosml/refuge2/versions/1/REFUGE2/val/images"
    val_mask_dir = "/Users/matthewlee/.cache/kagglehub/datasets/victorlemosml/refuge2/versions/1/REFUGE2/val/mask"

    # load predicted vcdrs
    pred = {}
    with open("vcdr_predictions.csv", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            pred[row["filename"]] = float(row["vcdr"])

    errors = []
    abs_errors = []
    within_005 = 0
    within_010 = 0
    used = 0

    for fname, vcdr_pred in pred.items():
        base, _ = os.path.splitext(fname)
        mask_path = os.path.join(val_mask_dir, base + ".bmp")
        if not os.path.exists(mask_path):
            # some datasets use .png
            mask_path = os.path.join(val_mask_dir, base + ".png")
        if not os.path.exists(mask_path):
            continue

        mask_raw = np.array(Image.open(mask_path).convert("L"), dtype=np.uint8)

        cup_gt  = (mask_raw == 0)
        disc_gt = (mask_raw == 0) | (mask_raw == 128)

        vcdr_gt = vcdr_from_masks(cup_gt, disc_gt)
        if vcdr_gt is None:
            continue

        ae = abs(vcdr_pred - vcdr_gt)
        abs_errors.append(ae)
        used += 1
        if ae <= 0.05: within_005 += 1
        if ae <= 0.10: within_010 += 1

    if used == 0:
        print("No samples evaluated. Check mask paths/extensions and CSV filenames.")
        return

    mae = float(np.mean(abs_errors))
    med = float(np.median(abs_errors))
    print(f"Evaluated {used} images")
    print(f"MAE (|pred-gt|): {mae:.4f}")
    print(f"Median AE:      {med:.4f}")
    print(f"% within 0.05:  {within_005/used*100:.2f}%")
    print(f"% within 0.10:  {within_010/used*100:.2f}%")

if __name__ == "__main__":
    main()