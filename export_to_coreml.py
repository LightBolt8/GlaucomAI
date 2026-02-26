import torch
import coremltools as ct
from model import UNET

# ---- CONFIG ----
H = 256
W = 256
IN_CHANNELS = 3
OUT_CHANNELS = 1  # change if your model outputs 2 classes etc.

def extract_state_dict(ckpt):
    if not isinstance(ckpt, dict):
        return ckpt
    for key in ["state_dict", "model_state_dict", "net", "model"]:
        if key in ckpt and isinstance(ckpt[key], dict):
            return ckpt[key]
    return ckpt  # might already be a raw state_dict

def load_model(ckpt_path: str):
    print(f"Loading {ckpt_path} ...")
    model = UNET(in_channels=IN_CHANNELS, out_channels=OUT_CHANNELS)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = extract_state_dict(ckpt)

    # remove DataParallel "module." prefix if present
    state = {k.replace("module.", ""): v for k, v in state.items()}

    model.load_state_dict(state, strict=True)
    model.eval()
    return model

def convert_to_mlmodel(model: torch.nn.Module, name: str):
    print(f"Tracing {name} ...")
    example = torch.randn(1, IN_CHANNELS, H, W)
    ts = torch.jit.trace(model, example)

    print(f"Converting {name} to Core ML (this can take a bit) ...")
    mlmodel = ct.convert(
        ts,
        inputs=[ct.TensorType(name="image", shape=(1, IN_CHANNELS, H, W))],
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.iOS16,
    )

    out_path = f"{name}.mlpackage"
    mlmodel.save(out_path)
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    cup_model = load_model("checkpoint_cup.pth.tar")
    disc_model = load_model("checkpoint_disc.pth.tar")

    convert_to_mlmodel(cup_model, "CupUNet")
    convert_to_mlmodel(disc_model, "DiscUNet")