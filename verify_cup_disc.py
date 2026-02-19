# """
# Read REFUGE2 images and masks, draw cup and disc from the original masks,
# and save side-by-side images to a folder. Uses only PIL (no matplotlib).
# """
# import os
# import numpy as np
# from PIL import Image


# def resolve_split_dirs(base_dir, split):
#     images_dir = os.path.join(base_dir, "REFUGE2", split, "images")
#     mask_dir = os.path.join(base_dir, "REFUGE2", split, "mask")
#     if os.path.isdir(images_dir) and os.path.isdir(mask_dir):
#         return images_dir, mask_dir
#     for root, _, _ in os.walk(base_dir):
#         if os.path.basename(root).lower() == split.lower():
#             im = os.path.join(root, "images")
#             ma = os.path.join(root, "mask")
#             if os.path.isdir(im) and os.path.isdir(ma):
#                 return im, ma
#     return None, None


# def main():
#     try:
#         import kagglehub
#         base_dir = kagglehub.dataset_download("victorlemosml/refuge2")
#     except Exception as e:
#         raise SystemExit(f"Need REFUGE2 data (kagglehub). {e}")

#     out_folder = "saved_images/mask_preview"
#     os.makedirs(out_folder, exist_ok=True)
#     pad = 4  # pixels between panels

#     for split in ("train", "val"):
#         img_dir, mask_dir = resolve_split_dirs(base_dir, split)
#         if not img_dir or not mask_dir:
#             print(f"No data for {split}, skipping")
#             continue

#         mask_files = {os.path.splitext(n)[0]: os.path.join(mask_dir, n)
#                      for n in os.listdir(mask_dir)
#                      if os.path.splitext(n)[1].lower() in (".bmp", ".png", ".jpg")}
#         count = 0
#         for name in sorted(os.listdir(img_dir)):
#             base, ext = os.path.splitext(name)
#             if ext.lower() not in (".jpg", ".jpeg", ".png"):
#                 continue
#             if base not in mask_files:
#                 continue
#             img_path = os.path.join(img_dir, name)
#             mask_path = mask_files[base]

#             img = np.array(Image.open(img_path).convert("RGB"))
#             mask = np.array(Image.open(mask_path).convert("L"), dtype=np.uint8)
#             h, w = img.shape[:2]
#             cup = (mask == 0)
#             disc = (mask != 255)

#             # Red overlay for cup, blue for disc (RGB)
#             cup_rgb = np.zeros((h, w, 3), dtype=np.uint8)
#             cup_rgb[cup] = [255, 0, 0]
#             disc_rgb = np.zeros((h, w, 3), dtype=np.uint8)
#             disc_rgb[disc] = [0, 0, 255]
#             raw_rgb = np.stack([mask, mask, mask], axis=-1)

#             img_pil = Image.fromarray(img)
#             cup_overlay = Image.fromarray((0.5 * img + 0.5 * cup_rgb).clip(0, 255).astype(np.uint8))
#             disc_overlay = Image.fromarray((0.5 * img + 0.5 * disc_rgb).clip(0, 255).astype(np.uint8))
#             raw_pil = Image.fromarray(raw_rgb)

#             total_w = 4 * w + 3 * pad
#             out = Image.new("RGB", (total_w, h), (255, 255, 255))
#             out.paste(img_pil, (0, 0))
#             out.paste(cup_overlay, (w + pad, 0))
#             out.paste(disc_overlay, (2 * w + 2 * pad, 0))
#             out.paste(raw_pil, (3 * w + 3 * pad, 0))
#             out.save(os.path.join(out_folder, f"{split}_{base}.png"))
#             count += 1

#         print(f"Saved {count} previews for {split} -> {out_folder}")

#     print(f"Done. All images in {out_folder}")


# if __name__ == "__main__":
#     main()
