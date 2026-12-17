"""Study U-Net. Components adapted by Xiaorou Zheng (2021)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class double_conv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(double_conv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        x = self.conv(x)
        return x


class double_down_max(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(double_down_max, self).__init__()
        self.mpconv = nn.Sequential(
            nn.MaxPool2d(2),
            double_conv(in_ch, out_ch)
        )
    def forward(self, x):
        x = self.mpconv(x)
        return x

class unet_up(nn.Module):
    def __init__(self, in_ch, out_ch, bilinear=False):
        super(unet_up, self).__init__()
        if bilinear:
            self.up = nn.Sequential(nn.UpsamplingBilinear2d(scale_factor=2),
                                    nn.Conv2d(in_ch, in_ch//2, kernel_size=2, padding=0),
                                    nn.ReLU(inplace=True))
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch//2, kernel_size=4, stride=2)
        self.conv = double_conv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = int(x2.size()[2] - x1.size()[2])
        diffX = int(x2.size()[3] - x1.size()[3])
        pad=(diffX // 2, diffX - diffX//2,diffY // 2, diffY - diffY//2)
        x1 = F.pad(x1, pad)
        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        return x

class UNet(nn.Module):
    def __init__(self,  n_classes, in_channels=3, pretrained = False, ignore_index=-1, weight=None):
        super(UNet, self).__init__()
        self.n_channels = in_channels
        self.n_classes = n_classes
        self.inc= double_conv(in_channels, 64)
        self.down1 =double_down_max(64, 128)
        self.down2 =double_down_max(128, 256)
        self.down3 =double_down_max(256, 512)
        self.down4 =double_down_max(512, 1024)
        self.up1 = unet_up(1024, 512)
        self.up2 = unet_up(512, 256)
        self.up3 = unet_up(256, 128)
        self.up4 = unet_up(128, 64)
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1, padding=0)

    def forward(self,x,labels=None, th=1.0):
        x = self.inc(x)
        x1 = x
        x = self.down1(x)
        x2 = x
        x=self.down2(x)
        x3 = x
        x=self.down3(x)
        x4 = x
        x= self.down4(x)
        x = self.up1(x, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        x = self.outc(x)
        return x
