import os
import torch
import torchvision
from dataset import RefugeDataset
from torch.utils.data import DataLoader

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

def check_accuracy(loader, model, device="cuda"):
    def top_bottom_indices(binary_mask_hw: torch.Tensor):
        # binary_mask_hw: (H, W) boolean/byte tensor
        rows_any = binary_mask_hw.any(dim=1)  # (H,)
        idx = torch.nonzero(rows_any, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return None, None
        return int(idx[0].item()), int(idx[-1].item())

    total_top_diff = 0.0
    total_bottom_diff = 0.0
    num_samples = 0
    model.eval()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device).unsqueeze(1)
            preds = torch.sigmoid(model(x)) > 0.5
            y_bin = y > 0.5

            bsz = preds.shape[0]
            for i in range(bsz):
                pred_mask = preds[i, 0].bool()
                gt_mask = y_bin[i, 0].bool()
                pt, pb = top_bottom_indices(pred_mask)
                gt_t, gt_b = top_bottom_indices(gt_mask)
                if pt is None or gt_t is None:
                    # Skip samples without any foreground in either prediction or ground truth
                    continue
                total_top_diff += abs(pt - gt_t)
                total_bottom_diff += abs(pb - gt_b)
                num_samples += 1

    if num_samples == 0:
        print("No valid samples with foreground to compute top/bottom differences.")
    else:
        avg_top_diff = total_top_diff / num_samples
        avg_bottom_diff = total_bottom_diff / num_samples
        print(f"Avg top row difference (pixels): {avg_top_diff:.2f} over {num_samples} samples")
        print(f"Avg bottom row difference (pixels): {avg_bottom_diff:.2f} over {num_samples} samples")
    model.train()

def save_predictions_as_imgs(
    loader, model, folder="saved_images/", device="cuda"
):
    model.eval()
    for idx, (x, y) in enumerate(loader):
        x = x.to(device=device)
        with torch.no_grad():
            preds = torch.sigmoid(model(x))
            preds = (preds > 0.5).float()
        torchvision.utils.save_image(
            preds, f"{folder}/pred_{idx}.png"
        )
        torchvision.utils.save_image(y.unsqueeze(1), f"{folder}{idx}.png")

    model.train()