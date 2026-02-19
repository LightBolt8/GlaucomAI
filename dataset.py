import os
from PIL import Image
from torch.utils.data import Dataset
import numpy as np
import torch

class RefugeDataset(Dataset):
    """
    REFUGE2-style dataset:
    - Images and masks may live in separate directories.
    - Image filenames like T0001.jpg, G0001.jpg, V0001.jpg
    - Corresponding mask has the same basename with .bmp/.png extension, e.g., T0001.bmp
    """
    def __init__(self, image_dir, mask_dir, transform=None, label_mode="binary", debug_n=5):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.label_mode = label_mode  # "binary", "cup", "disc"

        # Build mask map by basename across common extensions
        mask_map = {}
        for mname in os.listdir(mask_dir):
            mbase, mext = os.path.splitext(mname)
            if mext.lower() in (".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"):
                mask_map[mbase] = os.path.join(mask_dir, mname)

        # Only index images we can pair with a mask by basename
        candidates = []
        for name in os.listdir(image_dir):
            base, ext = os.path.splitext(name)
            if ext.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
                if base in mask_map:
                    candidates.append(name)

        if not candidates:
            raise RuntimeError(
                f"No image/mask pairs found in REFUGE format under {image_dir} and {mask_dir}"
            )

        self.images = sorted(candidates)
        self._mask_map = mask_map

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_name = self.images[index]
        base, _ = os.path.splitext(image_name)
        img_path = os.path.join(self.image_dir, image_name)
        mask_path = self._mask_map[base]

        # 1. Load FULL RGB for Albumentations (CLAHE/Normalize need 3 channels)
        image = np.array(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        mask_raw = np.array(Image.open(mask_path).convert("L"), dtype=np.uint8)

        #if index == 0:  # only print once
            #print("Unique mask values:", np.unique(mask_raw))

        # 2. Label Logic
        if self.label_mode == "cup":
            mask = (mask_raw == 0).astype(np.float32) 
        elif self.label_mode == "disc":
            # Disc = cup (0) OR disc rim (128)
            mask = ((mask_raw == 0) | (mask_raw == 128)).astype(np.float32)
        else:
            mask = (mask_raw != 255).astype(np.float32)  # anything not background

        # 3. Apply Transforms on the 3-channel image
        if self.transform is not None:
            aug = self.transform(image=image, mask=mask)
            image, mask = aug["image"], aug["mask"]

        # 4. Keep 3 channels total: R,G plus dummy channel
        image = image[:2, :, :]                # (2,H,W)
        dummy = torch.zeros_like(image[:1])    # (1,H,W)
        image = torch.cat([image, dummy], dim=0)  # (3,H,W)

        return image, mask, image_name
