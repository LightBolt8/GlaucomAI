import torch
from model import UNET

model = UNET(in_channels=3, out_channels=1)

checkpoint = torch.load("checkpoint_disc.pth.tar", map_location="cpu")
model.load_state_dict(checkpoint["state_dict"])
model.eval()

dummy = torch.randn(1, 3, 256, 256)
print("Output shape:", model(dummy).shape)

traced = torch.jit.trace(model, dummy)
traced.save("DiscUNET.pt")

print("Disc model exported.")