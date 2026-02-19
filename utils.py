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
    # Always use REFUGE2 dataset format (image.jpg + mask.bmp by basename)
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
    )

    return train_loader, val_loader

def check_accuracy(loader, model, device="cpu"):
    total_correct_pixels = 0
    total_pixels = 0

    # Dice/IoU accumulators
    dice_sum = 0.0
    iou_sum = 0.0
    dice_count = 0

    def top_bottom_indices(binary_mask_hw: torch.Tensor):
        rows_any = binary_mask_hw.any(dim=1)  # (H,)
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
        for x, y in loader:
            x = x.to(device)
            y = y.to(device).unsqueeze(1)  # (B,1,H,W)

            preds = (torch.sigmoid(model(x)) > THRESHOLD)
            y_bin = (y > 0.5)

            # Pixel accuracy
            total_correct_pixels += (preds == y_bin).sum().item()
            total_pixels += preds.numel()

            # Dice/IoU per-sample (foreground class)
            # Flatten per sample
            p = preds.float().view(preds.shape[0], -1)
            t = y_bin.float().view(y_bin.shape[0], -1)

            intersection = (p * t).sum(dim=1)
            p_sum = p.sum(dim=1)
            t_sum = t.sum(dim=1)
            union = p_sum + t_sum - intersection

            dice = (2.0 * intersection + eps) / (p_sum + t_sum + eps)
            iou = (intersection + eps) / (union + eps)

            dice_sum += dice.sum().item()
            iou_sum += iou.sum().item()
            dice_count += preds.shape[0]

            # Top/bottom row diffs
            for i in range(preds.shape[0]):
                pred_mask = preds[i, 0].bool()
                gt_mask = y_bin[i, 0].bool()
                pt, pb = top_bottom_indices(pred_mask)
                gt_t, gt_b = top_bottom_indices(gt_mask)
                if pt is None or gt_t is None:
                    continue
                total_top_diff += abs(pt - gt_t)
                total_bottom_diff += abs(pb - gt_b)
                num_samples_tb += 1

    # Print + return
    if num_samples_tb == 0:
        avg_top_diff = float("nan")
        avg_bottom_diff = float("nan")
        print("No valid samples with foreground to compute top/bottom differences.")
    else:
        avg_top_diff = total_top_diff / num_samples_tb
        avg_bottom_diff = total_bottom_diff / num_samples_tb
        print(f"Avg top row difference (pixels): {avg_top_diff:.2f} over {num_samples_tb} samples")
        print(f"Avg bottom row difference (pixels): {avg_bottom_diff:.2f} over {num_samples_tb} samples")

    cup_acc = float("nan")
    if total_pixels > 0:
        cup_acc = 100.0 * total_correct_pixels / total_pixels
        print(f"Pixel accuracy: {cup_acc:.2f}%")

    avg_dice = dice_sum / max(dice_count, 1)
    avg_iou = iou_sum / max(dice_count, 1)
    print(f"Dice (foreground): {avg_dice:.4f}")
    print(f"IoU  (foreground): {avg_iou:.4f}")

    model.train()
    return avg_top_diff, avg_bottom_diff, cup_acc, avg_dice, avg_iou

def save_predictions_as_imgs(
    loader, model, folder="saved_images/", device="cuda"
):
    os.makedirs(folder, exist_ok=True)
    model.eval()
    for idx, (x, y) in enumerate(loader):
        x = x.to(device=device)
        with torch.no_grad():
            preds = torch.sigmoid(model(x))
            preds = (preds > THRESHOLD).float()
        # Original + cup prediction side by side for each sample in the batch
        for i in range(x.shape[0]):
            orig = x[i]  # (C, H, W)
            pred = preds[i]  # (1, H, W)
            if orig.shape[0] == 1:
                orig = orig.repeat(3, 1, 1)
            pred = pred.repeat(3, 1, 1)
            grid = torchvision.utils.make_grid([orig, pred], nrow=2, padding=4)
            torchvision.utils.save_image(grid, f"{folder}/batch{idx}_sample{i}.png")
        # Also save ground truth for reference (optional)
        torchvision.utils.save_image(y.unsqueeze(1), f"{folder}/gt_{idx}.png")

    model.train()

def save_sample_comparisons(loader, model, folder="saved_images/comparisons/", device="cuda", num_samples=3):
    os.makedirs(folder, exist_ok=True)
    model.eval()
    saved = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device=device)         # (B,C,H,W) where C can be 1 or 3
            y = y.to(device=device)         # (B,H,W)
            preds = (torch.sigmoid(model(x)) > THRESHOLD).float()  # (B,1,H,W)

            for i in range(x.shape[0]):
                if saved >= num_samples:
                    break

                img = x[i]                  # (C,H,W)
                gt  = y[i].unsqueeze(0)     # (1,H,W)
                pr  = preds[i]              # (1,H,W)

                # --- ensure all are 3-channel for visualization ---
                if img.shape[0] == 1:
                    img3 = img.repeat(3, 1, 1)
                elif img.shape[0] == 2:
                    # Add a zeroed-out Blue channel to make it (3, H, W)
                    blue_channel = torch.zeros((1, img.shape[1], img.shape[2]), device=img.device)
                    img3 = torch.cat([img, blue_channel], dim=0)
                else:
                    img3 = img

                gt3 = gt.repeat(3, 1, 1)
                pr3 = pr.repeat(3, 1, 1)
                # -----------------------------------------------

                grid = torchvision.utils.make_grid([img3, gt3, pr3], nrow=3)
                torchvision.utils.save_image(grid, f"{folder}/sample_{saved}.png")
                saved += 1

            if saved >= num_samples:
                break
    model.train()