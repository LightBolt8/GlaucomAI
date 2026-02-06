import os
from PIL import Image
from torch.utils.data import Dataset
import numpy as np

class RefugeDataset(Dataset):
    """
    REFUGE2-style dataset:
    - Images and masks may live in the same directory.
    - Image filenames like T0001.jpg, G0001.jpg, V0001.jpg
    - Corresponding mask has the same basename with .bmp extension, e.g., T0001.bmp
    """
    def __init__(self, image_dir, mask_dir, transform=None, label_mode="binary"):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.label_mode = label_mode  # "binary" (any>0), "cup" (255), "disc" (128)
        # Build mask map by basename across common extensions (handles .png in val)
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
            raise RuntimeError(f"No image/mask pairs found in REFUGE format under {image_dir} and {mask_dir}")
        self.images = candidates
        self._mask_map = mask_map

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_name = self.images[index]
        base, _ = os.path.splitext(image_name)
        img_path = os.path.join(self.image_dir, image_name)
        mask_path = self._mask_map[base]

        image = np.array(Image.open(img_path).convert("RGB"))
        mask_raw = np.array(Image.open(mask_path).convert("L"), dtype=np.float32)
        # Encode mask per label_mode
        if self.label_mode == "cup":
            mask = (mask_raw == 255).astype(np.float32)
        elif self.label_mode == "disc":
            mask = (mask_raw == 128).astype(np.float32)
        else:
            # binary: any non-zero is foreground
            mask = (mask_raw > 0).astype(np.float32)

        if self.transform is not None:
            aug = self.transform(image=image, mask=mask)
            image, mask = aug["image"], aug["mask"]
        return image, mask