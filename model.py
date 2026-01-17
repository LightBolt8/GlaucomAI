import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms.functional as TF

class DoubleConv(nn.Module):
    def __init__ (self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(   # Creates a sequence of layers (applied in order)
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias = False),  # 2D convolution layer
            nn.BatchNorm2d(out_channels),    # Normalizes outputs to stabilize training
            nn.ReLU(inplace = True),          # Adds non-linearity
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias = False),  # Another convolution
            nn.BatchNorm2d(out_channels),    # Normalization layer
            nn.ReLU(inplace = True),         # Non-linearity
        )

    def forward(self, x):
        return self.conv(x)             # Defines forward pass through the conv block

class UNET(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        super(UNET,self).__init__()     # Initialize parent class
        self.downs = nn.ModuleList()    # Stores downsampling layers
        self.ups = nn.ModuleList()      # Stores upsampling layers
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)  # Reduces spatial size by half

        # down part
        for feature in features:
            self.downs.append(DoubleConv(in_channels, feature))
            in_channels = feature

        # up part
        for feature in reversed(features):
            self.ups.append(
                nn.ConvTranspose2d(
                    feature*2, feature, kernel_size = 2, stride = 2 # Double height, width
                )
            )
            self.ups.append(DoubleConv(feature*2, feature))

        self.bottleneck = DoubleConv(features[-1], features[-1]*2)
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size = 1)

    def forward(self,x):
        skip_connections = []
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip_connection = skip_connections[idx//2]

            if x.shape != skip_connection.shape: #make sure same dimensions
                x = TF.resize(x,size = skip_connection.shape[2:])   

            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx+1](concat_skip)
            

        return self.final_conv(x)
    
def test():
    x = torch.randn((3,1,160,160))
    model = UNET(in_channels=1, out_channels=1)
    preds = model(x)
    print(preds.shape)
    print(x.shape)
    assert preds.shape == x.shape

if __name__ == "__main__":
    test()