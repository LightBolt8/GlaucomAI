# utils.py
import os
import torch
import torchvision
from dataset import RefugeDataset
from torch.utils.data import DataLoader

THRESHOLD = 0.5


def save_checkpoint(state, filename="my_checkpoint.pth.tar"):
    print("=> Saving checkpoint")
    torch.save(state, filename)


def load_checkpoint(checkpoint, model):
    print("=> Loading checkpoint")
    model.load_state_dict(checkpoint["state_dict"])


def get_loaders(
    train_dir,
    train_maskdir,
    val_dir,
    val_maskdir,
    batch_size,
    train_transform,
    val_transform,
    num_workers=4,
    pin_memory=True,
    label_mode="binary",
):
    train_ds = RefugeDataset(
        image_dir=train_dir,
        mask_dir=train_maskdir,
        transform=train_transform,
        label_mode=label_mode,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=True,
    )

    val_ds = RefugeDataset(
        image_dir=val_dir,
        mask_dir=val_maskdir,
        transform=val_transform,
        label_mode=label_mode,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
        drop_last=False,
    )

    return train_loader, val_loader


def check_accuracy(loader, model, device="cpu"):
    total_correct_pixels = 0
    total_pixels = 0

    hard_dice_sum = 0.0
    hard_iou_sum = 0.0
    count = 0

    def top_bottom_indices(binary_mask_hw: torch.Tensor):
        rows_any = binary_mask_hw.any(dim=1)
        idx = torch.nonzero(rows_any, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return None, None
        return int(idx[0].item()), int(idx[-1].item())

    total_top_diff = 0.0
    total_bottom_diff = 0.0
    num_samples_tb = 0

    model.eval()
    eps = 1e-8

    with torch.no_grad():
        printed = False

        for x, y, _ in loader:
            x = x.to(device)
            y = y.to(device)

            # Ensure y is (B,1,H,W)
            if y.ndim == 3:  # (B,H,W)
                y = y.unsqueeze(1)

            y_bin = (y > 0.5)

            logits = model(x)
            if not printed:
                print("logits min/max:", logits.min().item(), logits.max().item())
                print("y shape:", y.shape, "y min/max:", y.min().item(), y.max().item())
                print("gt foreground %:", y_bin.float().mean().item())
                printed = True

            probs = torch.sigmoid(logits)
            preds = probs > THRESHOLD

            # Pixel accuracy (not very informative for tiny cups, but ok to log)
            total_correct_pixels += (preds == y_bin).sum().item()
            total_pixels += preds.numel()

            # Flatten
            p_hard = preds.float().view(preds.shape[0], -1)
            t = y_bin.float().view(y_bin.shape[0], -1)

            # Hard Dice/IoU
            inter = (p_hard * t).sum(dim=1)
            p_sum = p_hard.sum(dim=1)
            t_sum = t.sum(dim=1)
            union = p_sum + t_sum - inter

            hard_dice = (2.0 * inter + eps) / (p_sum + t_sum + eps)
            hard_iou = (inter + eps) / (union + eps)

            hard_dice_sum += hard_dice.sum().item()
            hard_iou_sum += hard_iou.sum().item()
            count += preds.shape[0]

            # Top/bottom diffs: require GT foreground only
            for i in range(preds.shape[0]):
                pred_mask = preds[i, 0].bool()
                gt_mask = y_bin[i, 0].bool()

                gt_t, gt_b = top_bottom_indices(gt_mask)
                if gt_t is None:
                    continue  # no cup in GT

                pt, pb = top_bottom_indices(pred_mask)
                if pt is None:
                    # model predicted nothing: max penalty
                    pt, pb = 0, pred_mask.shape[0] - 1

                total_top_diff += abs(pt - gt_t)
                total_bottom_diff += abs(pb - gt_b)
                num_samples_tb += 1

    if num_samples_tb == 0:
        avg_top_diff = float("nan")
        avg_bottom_diff = float("nan")
        print("No GT-foreground samples to compute top/bottom differences.")
    else:
        avg_top_diff = total_top_diff / num_samples_tb
        avg_bottom_diff = total_bottom_diff / num_samples_tb
        print(f"Avg top row difference (pixels): {avg_top_diff:.2f} over {num_samples_tb} GT-foreground samples")
        print(f"Avg bottom row difference (pixels): {avg_bottom_diff:.2f} over {num_samples_tb} GT-foreground samples")

    cup_acc = float("nan")
    if total_pixels > 0:
        cup_acc = 100.0 * total_correct_pixels / total_pixels
        print(f"Pixel accuracy: {cup_acc:.2f}%")

    avg_hard_dice = hard_dice_sum / max(count, 1)
    avg_hard_iou = hard_iou_sum / max(count, 1)

    print(f"Dice (hard @ {THRESHOLD}): {avg_hard_dice:.4f}")
    print(f"IoU  (hard @ {THRESHOLD}): {avg_hard_iou:.4f}")

    # Soft Dice intentionally removed/commented out:
    # - For tiny cup masks, soft Dice can be misleading early due to calibration/probability mass.
    # - Use hard Dice/IoU (and optionally threshold sweeps) as your primary metrics.

    model.train()
    return avg_top_diff, avg_bottom_diff, cup_acc, avg_hard_dice, avg_hard_iou


def save_predictions_as_imgs(loader, model, folder="saved_images/", device="cuda"):
    os.makedirs(folder, exist_ok=True)
    model.eval()

    for idx, (x, y, _) in enumerate(loader):
        x = x.to(device=device)
        with torch.no_grad():
            preds = torch.sigmoid(model(x))
            preds = (preds > THRESHOLD).float()

        # Original + prediction side by side
        for i in range(x.shape[0]):
            orig = x[i]  # (C,H,W)
            pred = preds[i]  # (1,H,W)

            if orig.shape[0] == 1:
                orig = orig.repeat(3, 1, 1)

            pred = pred.repeat(3, 1, 1)
            grid = torchvision.utils.make_grid([orig, pred], nrow=2, padding=4)
            torchvision.utils.save_image(grid, f"{folder}/batch{idx}_sample{i}.png")

        # Save ground truth for reference
        torchvision.utils.save_image(y.unsqueeze(1).float().cpu(), f"{folder}/gt_{idx}.png")

    model.train()


def save_sample_comparisons(loader, model, folder="saved_images/comparisons/", device="cuda", num_samples=3):
    os.makedirs(folder, exist_ok=True)
    model.eval()

    saved = 0
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device=device)  # (B,C,H,W)
            y = y.to(device=device)  # (B,H,W) or (B,1,H,W) depending on dataset
            preds = (torch.sigmoid(model(x)) > THRESHOLD).float()  # (B,1,H,W)

            for i in range(x.shape[0]):
                if saved >= num_samples:
                    break

                img = x[i]  # (C,H,W)

                # Make gt shape (1,H,W)
                if y.ndim == 4:
                    gt = y[i]          # (1,H,W)
                else:
                    gt = y[i].unsqueeze(0)  # (1,H,W)

                pr = preds[i]  # (1,H,W)

                # Ensure all are 3-channel for visualization
                if img.shape[0] == 1:
                    img3 = img.repeat(3, 1, 1)
                elif img.shape[0] == 2:
                    blue_channel = torch.zeros((1, img.shape[1], img.shape[2]), device=img.device)
                    img3 = torch.cat([img, blue_channel], dim=0)
                else:
                    img3 = img

                gt3 = gt.repeat(3, 1, 1)
                pr3 = pr.repeat(3, 1, 1)

                grid = torchvision.utils.make_grid([img3, gt3, pr3], nrow=3)
                torchvision.utils.save_image(grid, f"{folder}/sample_{saved}.png")
                saved += 1

            if saved >= num_samples:
                break

    model.train()
