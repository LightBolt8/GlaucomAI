import torch
import coremltools as ct
from model import UNET  # adjust import if needed

DEVICE = "cpu"

def build_model():
    # Adjust args to match YOUR UNET constructor
    return UNET(in_channels=3, out_channels=1).to(DEVICE)

def load_checkpoint(model, checkpoint_path: str):
    ckpt = torch.load(checkpoint_path, map_location=DEVICE)

    # common checkpoint formats
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

    # remove DataParallel prefix if present
    clean = {k.replace("module.", ""): v for k, v in state.items()}

    model.load_state_dict(clean, strict=False)
    model.eval()
    return model

def export_to_coreml(model, out_name: str):
    example = torch.randn(1, 3, 256, 256, device=DEVICE)
    traced = torch.jit.trace(model, example)

    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.ImageType(
                name="image",
                shape=example.shape,
                scale=1/255.0  # assumes you trained on 0..1 images
            )
        ],
        # You can omit this line; it can help on newer macOS/iOS combos
        convert_to="mlprogram"
    )

    mlmodel.save(out_name)
    print("Saved:", out_name)

if __name__ == "__main__":
    cup_model = build_model()
    disc_model = build_model()

    cup_model  = load_checkpoint(cup_model,  "checkpoint_cup.pth.tar")
    disc_model = load_checkpoint(disc_model, "checkpoint_disc.pth.tar")

    export_to_coreml(cup_model,  "CupSegmentation.mlmodel")
    export_to_coreml(disc_model, "DiscSegmentation.mlmodel")

#pip install coremltools torch torchvision
#python export_coreml.py