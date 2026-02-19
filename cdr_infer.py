import csv
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

from model import UNET
from utils import get_loaders, load_checkpoint

THRESH_MASK = 0.5  # threshold for cup/disc segmentation
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def vertical_diameter(mask_hw: torch.Tensor):
    rows = mask_hw.any(dim=1)
    idx = torch.nonzero(rows).squeeze(-1)
    if idx.numel() == 0:
        return None
    return int(idx[-1] - idx[0] + 1)


def vcdr_from_masks(cup_hw: torch.Tensor, disc_hw: torch.Tensor):
    cup = cup_hw.bool()
    disc = disc_hw.bool()
    cup = cup & disc  # enforce containment

    disc_h = vertical_diameter(disc)
    if disc_h is None or disc_h == 0:
        return None

    cup_h = vertical_diameter(cup)
    if cup_h is None:
        return 0.0

    return cup_h / disc_h


@torch.no_grad()
def infer_vcdr(loader, disc_model, cup_model):
    disc_model.eval()
    cup_model.eval()

    results = []
    for x, _y, names in loader:
        x = x.to(DEVICE)

        disc = (torch.sigmoid(disc_model(x)) > THRESH_MASK)[:, 0]  # (B,H,W)
        cup  = (torch.sigmoid(cup_model(x))  > THRESH_MASK)[:, 0]  # (B,H,W)

        for i in range(x.size(0)):
            r = vcdr_from_masks(cup[i], disc[i])
            if r is not None:
                results.append((names[i], float(r)))

    return results


def main():
    print("DEVICE:", DEVICE)

    val_transform = A.Compose([
        A.LongestMaxSize(max_size=256),
        A.PadIfNeeded(
            min_height=256, min_width=256,
            border_mode=cv2.BORDER_CONSTANT,
            fill=0, fill_mask=0,
        ),
        A.CLAHE(clip_limit=(1.0, 2.0), tile_grid_size=(8, 8), p=1.0),
        A.Normalize(mean=[0, 0, 0], std=[1, 1, 1], max_pixel_value=255),
        ToTensorV2(),
    ])

    img_dir = "/Users/matthewlee/.cache/kagglehub/datasets/victorlemosml/refuge2/versions/1/REFUGE2/val/images"
    mask_dir = "/Users/matthewlee/.cache/kagglehub/datasets/victorlemosml/refuge2/versions/1/REFUGE2/val/mask"

    _train_loader, loader = get_loaders(
        img_dir, mask_dir,
        img_dir, mask_dir,
        batch_size=4,
        train_transform=val_transform,
        val_transform=val_transform,
        num_workers=0,
        pin_memory=False,
        label_mode="disc",
    )

    disc_model = UNET(in_channels=3, out_channels=1).to(DEVICE)
    cup_model  = UNET(in_channels=3, out_channels=1).to(DEVICE)

    load_checkpoint(torch.load("checkpoint_disc.pth.tar", map_location=DEVICE), disc_model)
    load_checkpoint(torch.load("checkpoint_cup.pth.tar",  map_location=DEVICE), cup_model)

    results = infer_vcdr(loader, disc_model, cup_model)
    vcdrs = [r for _, r in results]

    print(f"Computed vCDR for {len(vcdrs)} images")
    if vcdrs:
        vcdrs_sorted = sorted(vcdrs)
        mean = sum(vcdrs) / len(vcdrs)
        print("Zero vCDR count:", sum(1 for r in vcdrs if r == 0.0))
        print("Mean vCDR:", mean)
        print("Min/Median/Max vCDR:", vcdrs_sorted[0], vcdrs_sorted[len(vcdrs)//2], vcdrs_sorted[-1])

    with open("vcdr_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "vcdr"])
        w.writerows(results)
    print("Wrote vcdr_predictions.csv")


if __name__ == "__main__":
    main()
