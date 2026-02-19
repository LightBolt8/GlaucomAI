import os
import matplotlib.pyplot as plt
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
import torch.nn as nn
import torch.optim as optim
from model import UNET
import cv2
import numpy as np

from utils import (
    load_checkpoint,
    save_checkpoint,
    get_loaders,
    check_accuracy,
    save_predictions_as_imgs,
    save_sample_comparisons,
)

import utils
print("USING UTILS FROM:", utils.__file__)

# Hyperparameters etc.
LEARNING_RATE = 5e-5
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu") #for mac
print("DEVICE:", DEVICE)
BATCH_SIZE = 4 #16
NUM_EPOCHS = 50 #prob more for final run, but keep low for testing
NUM_WORKERS = 0
IMAGE_HEIGHT = 256 #1280 originally
IMAGE_WIDTH = 256 #1918 originally
PIN_MEMORY = True
LOAD_MODEL = False
# Target class for mask generation: "cup", "disc", or "binary" (cup OR disc)
TARGET_CLASS = "cup"
CHECKPOINT_NAME = f"checkpoint_{TARGET_CLASS}.pth.tar"

# --- helper: turn RG (H,W,2) into RGB-like (H,W,3) by adding a dummy channel ---
def add_dummy_channel(image, **kwargs):
    """
    Albumentations-compatible. If image is HxWx2, append a zero channel -> HxWx3.
    If already HxWx3, leave it alone.
    """
    if image.ndim == 3 and image.shape[2] == 2:
        dummy = np.zeros((image.shape[0], image.shape[1], 1), dtype=image.dtype)
        image = np.concatenate([image, dummy], axis=2)
    return image

def train_fn(train_loader, model, optimizer, loss_fn, scaler, use_cuda_amp):
    loop = tqdm(train_loader)
    total_loss = 0.0
    printed_stats = False

    for batch_idx, (data, targets, _) in enumerate(loop):
        data = data.to(device=DEVICE)
        targets = targets.float().unsqueeze(1).to(device=DEVICE)

        if not printed_stats:
            print("mask unique:", torch.unique(targets))
            print("foreground %:", (targets > 0.5).float().mean().item())
            printed_stats = True

        # Forward
        if use_cuda_amp:
            with torch.cuda.amp.autocast(enabled=use_cuda_amp):
                predictions = model(data)
                loss = loss_fn(predictions, targets)
        else:
            predictions = model(data)
            loss = loss_fn(predictions, targets)

        # Backward
        optimizer.zero_grad()
        if use_cuda_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        loop.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(train_loader)
    return avg_loss

class BCEDiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.smooth = smooth

    def forward(self, logits, targets):
        # logits/targets: (B,1,H,W)
        bce = self.bce(logits, targets)

        probs = torch.sigmoid(logits)

        # per-sample dice
        probs_f = probs.view(probs.size(0), -1)
        targets_f = targets.view(targets.size(0), -1)

        intersection = (probs_f * targets_f).sum(dim=1)
        denom = probs_f.sum(dim=1) + targets_f.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        dice_loss = 1.0 - dice.mean()

        return bce + dice_loss

# def visualize_augmentations(loader, folder="debug_viz"):
#     os.makedirs(folder, exist_ok=True)

#     images, masks = next(iter(loader))
#     print("DEBUG batch shapes:", images.shape, masks.shape)  # <-- key

#     for i in range(min(len(images), 4)):
#         # images[i]: (C,H,W) -> (H,W,C)
#         img = images[i].permute(1, 2, 0).cpu().numpy()
#         mask = masks[i].cpu().numpy()

#         # Matplotlib needs (H,W,3) or (H,W) or (H,W,4)
#         if img.shape[2] == 2:
#             dummy = np.zeros((img.shape[0], img.shape[1], 1), dtype=img.dtype)
#             img_rgb = np.concatenate([img, dummy], axis=2)  # -> (H,W,3)
#         elif img.shape[2] == 3:
#             img_rgb = img
#         elif img.shape[2] == 1:
#             img_rgb = np.repeat(img, 3, axis=2)
#         else:
#             img_rgb = img[:, :, :3]  # fallback

#         img_rgb = np.clip(img_rgb, 0, 1)

#         plt.figure(figsize=(12, 4))

#         plt.subplot(1, 3, 1)
#         plt.title("Input (visualized as 3ch)")
#         plt.imshow(img_rgb)

#         plt.subplot(1, 3, 2)
#         plt.title(f"{TARGET_CLASS.capitalize()} Mask")
#         plt.imshow(mask, cmap="gray")

#         plt.subplot(1, 3, 3)
#         plt.title("Overlay")
#         plt.imshow(img_rgb)
#         plt.imshow(mask, cmap="jet", alpha=0.3)

#         plt.savefig(f"{folder}/batch_check_{i}.png")
#         plt.close()

#     print(f"Saved debug images to '{folder}/'")

def main():
    try:
        import kagglehub
        kaggle_path = kagglehub.dataset_download("victorlemosml/refuge2")
        print(f"Kaggle dataset downloaded to: {kaggle_path}")
    except Exception as e:
        raise RuntimeError(f"REFUGE2 Kaggle download required but failed: {e}")

    # Resolve REFUGE2 split directories from KaggleHub path.
    def resolve_split_dirs(base_dir, split):
        candidate_root = os.path.join(base_dir, "REFUGE2", split)
        images_dir = os.path.join(candidate_root, "images")
        mask_dir = os.path.join(candidate_root, "mask")
        if os.path.isdir(images_dir) and os.path.isdir(mask_dir):
            return images_dir, mask_dir
        # Fallback: recursive search
        found_images, found_mask = None, None
        for root, dirs, files in os.walk(base_dir):
            if os.path.basename(root).lower() == split.lower():
                cand_images = os.path.join(root, "images")
                cand_mask = os.path.join(root, "mask")
                if os.path.isdir(cand_images) and os.path.isdir(cand_mask):
                    found_images, found_mask = cand_images, cand_mask
                    break
        return found_images, found_mask

    train_img_dir, train_mask_dir = resolve_split_dirs(kaggle_path, "train")
    val_img_dir, val_mask_dir = resolve_split_dirs(kaggle_path, "val")

    print("VAL IMG DIR:", val_img_dir)
    print("VAL MASK DIR:", val_mask_dir)

    if not (train_img_dir and train_mask_dir and val_img_dir and val_mask_dir):
        raise RuntimeError(
            "Could not locate REFUGE2 split folders under KaggleHub path. "
            "Expected '<...>/REFUGE2/{train,val}/{images,mask}'."
        )

    train_transform = A.Compose([
        A.LongestMaxSize(max_size=256),
        A.PadIfNeeded(
            min_height=256, min_width=256,
            border_mode=cv2.BORDER_CONSTANT,
            fill=0, fill_mask=0,
        ),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
        A.CLAHE(clip_limit=(1.0, 2.0), tile_grid_size=(8, 8), p=1.0),
        A.Lambda(image=add_dummy_channel),
        # Use 3 values for mean/std to match the 3-channel input
        A.Normalize(mean=[0, 0, 0], std=[1, 1, 1], max_pixel_value=255),
        ToTensorV2(),
    ])

    val_transforms = A.Compose([#A.Resize(256, 256), #don't distort aspect ratio for val, just longest max size
        A.LongestMaxSize(max_size=256),
        A.PadIfNeeded(
        min_height=256,
        min_width=256,
        border_mode=cv2.BORDER_CONSTANT,
        fill = 0,#fill=(255, 255, 255),   # image padding color
        fill_mask=0,            # mask padding value
        ),
        A.CLAHE(clip_limit=(1.0, 2.0), tile_grid_size=(8, 8), p=1.0),A.Lambda(image=add_dummy_channel),
        A.Normalize(mean=[0,0,0], std=[1,1,1], max_pixel_value=255),
        ToTensorV2(),
    ])

    model = UNET(in_channels=3, out_channels=1).to(DEVICE)
    loss_fn = BCEDiceLoss() #loss_fn = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    train_loader, val_loader = get_loaders(
        train_img_dir,
        train_mask_dir,
        val_img_dir,
        val_mask_dir,
        BATCH_SIZE,
        train_transform,
        val_transforms,
        NUM_WORKERS,
        PIN_MEMORY,
        label_mode=TARGET_CLASS,
    )

    # Visualize augmentations on a sample batch
    #visualize_augmentations(train_loader)

    if LOAD_MODEL:
        load_checkpoint(torch.load(CHECKPOINT_NAME, map_location=DEVICE), model)

    use_cuda_amp = (DEVICE == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_cuda_amp)

    def compute_val_loss(loader, model, loss_fn):
        model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for x, y, _ in loader:
                x = x.to(DEVICE)
                y = y.float().unsqueeze(1).to(DEVICE)

                preds = model(x)
                loss = loss_fn(preds, y)
                total_loss += loss.item()

        model.train()
        return total_loss / len(loader)

    # Metric history per epoch
    train_top_hist, train_bot_hist = [], []
    val_top_hist, val_bot_hist = [], []
    train_loss_hist = []
    val_loss_hist = []
    train_dice_hist, val_dice_hist = [], []
    train_iou_hist,  val_iou_hist  = [], []

    os.makedirs("saved_images", exist_ok=True)
    os.makedirs("saved_images/comparisons", exist_ok=True)

    best_val_dice = -1.0

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch [{epoch+1}/{NUM_EPOCHS}]")

        train_loss = train_fn(train_loader, model, optimizer, loss_fn, scaler, use_cuda_amp)
        train_loss_hist.append(train_loss)

        print(f"Average Train Loss: {train_loss:.4f}")
        val_loss = compute_val_loss(val_loader, model, loss_fn)
        val_loss_hist.append(val_loss)

        print(f"Average Val Loss: {val_loss:.4f}")

        print("Train metrics:")
        t_top, t_bot, t_acc, t_dice, t_iou = check_accuracy(train_loader, model, device=DEVICE)

        print("Val metrics:")
        v_top, v_bot, v_acc, v_dice, v_iou = check_accuracy(val_loader, model, device=DEVICE)

        if v_dice > best_val_dice:
            best_val_dice = v_dice
            print("Saving best model...")
            save_checkpoint({
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict()
            }, filename=CHECKPOINT_NAME)


        train_top_hist.append(t_top); train_bot_hist.append(t_bot)
        val_top_hist.append(v_top);   val_bot_hist.append(v_bot)
        train_dice_hist.append(t_dice)
        val_dice_hist.append(v_dice)
        train_iou_hist.append(t_iou)
        val_iou_hist.append(v_iou)

        # check accuracy (top/bottom diffs) on train and val (robust to None)
        # t_res = check_accuracy(train_loader, model, device=DEVICE)
        # if not isinstance(t_res, tuple) or len(t_res) != 3:
        #     t_top, t_bot = float("nan"), float("nan")
        # else:
        #     t_top, t_bot, _ = t_res
        # v_res = check_accuracy(val_loader, model, device=DEVICE)
        # if not isinstance(v_res, tuple) or len(v_res) != 3:
        #     v_top, v_bot = float("nan"), float("nan")
        # else:
        #     v_top, v_bot, _ = v_res
        # train_top_hist.append(t_top); train_bot_hist.append(t_bot)
        # val_top_hist.append(v_top);   val_bot_hist.append(v_bot)

        # print some examples to a folder
        if epoch == NUM_EPOCHS - 1:
            save_predictions_as_imgs(
                val_loader, model, folder="saved_images/", device=DEVICE
            )
            # Save 3 random side-by-side comparisons (image | GT | Pred)
            save_sample_comparisons(
                val_loader, model, folder="saved_images/comparisons/", device=DEVICE, num_samples=3
            )
        
        plt.figure()
        plt.plot(train_loss_hist); plt.plot(val_loss_hist)
        plt.savefig("saved_images/loss_curve.png", dpi=150)
        plt.close()

    # Plot metric curves
    try:
        epochs = list(range(1, NUM_EPOCHS + 1))
        #loss curve
        plt.figure(figsize=(8,5))
        plt.plot(epochs, train_loss_hist, label="Train Loss")
        plt.plot(epochs, val_loss_hist, label="Val Loss")
        plt.xlabel("Epoch")
        plt.ylabel("BCE + Dice Loss")
        plt.title("Loss Curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig("saved_images/loss_curve.png", dpi=150)
        plt.close()
        print("Saved loss curve to saved_images/loss_curve.png")
        os.makedirs("saved_images", exist_ok=True)

        # Dice curve
        plt.figure(figsize=(8,5))
        plt.plot(epochs, train_dice_hist, label="Train Dice")
        plt.plot(epochs, val_dice_hist, label="Val Dice")
        plt.xlabel("Epoch")
        plt.ylabel("Dice")
        plt.title("Dice Curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig("saved_images/dice_curve.png", dpi=150)
        plt.close()
        print("Saved dice curve to saved_images/dice_curve.png")

        # IoU curve
        plt.figure(figsize=(8,5))
        plt.plot(epochs, train_iou_hist, label="Train IoU")
        plt.plot(epochs, val_iou_hist, label="Val IoU")
        plt.xlabel("Epoch")
        plt.ylabel("IoU")
        plt.title("IoU Curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig("saved_images/iou_curve.png", dpi=150)
        plt.close()
        print("Saved IoU curve to saved_images/iou_curve.png")
    except Exception as e:
        print(f"Could not save metric plot: {e}")


if __name__ == "__main__":
    main()