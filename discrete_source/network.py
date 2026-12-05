import torch
import torch.nn as nn
import torch.nn.functional as F

from net.ssd_net import SSDNet
from net.cmk_net import CMKNet
from net.band_information import band_information_loss
from net.discrete_source_band import discrete_source_band
from net.edg_net import EdgNet
from task_loss import CMKLoss, EdgLoss, FusionLoss, SSDLoss, Sobelxy


class MConv_Dou(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MConv_Dou, self).__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU()
        )

        # ouc
        self.ouc_mconv = nn.Conv2d(out_channels, 1, kernel_size=1)

    def forward(self, x, y):
        z_cat = torch.cat((x, y), dim=1)
        fea_conv = self.conv_block(z_cat)
        l_conv = F.tanh(self.ouc_mconv(fea_conv))
        return fea_conv, l_conv


class MConv_Sig(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MConv_Sig, self).__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU()
        )
        # ouc
        self.ouc_mconv = nn.Conv2d(out_channels, 1, kernel_size=1)

    def forward(self, x):
        fea_conv = self.conv_block(x)
        l_conv = F.tanh(self.ouc_mconv(fea_conv))
        return fea_conv, l_conv


def save_grad(grads, name):
    def hook(grad):
        grads[name] = grad

    return hook


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        return self.double_conv(x)
    
    
class SingleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        return self.double_conv(x)


class OutConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return F.tanh(self.conv(x))


class MLFNet(nn.Module):
    """CMK reconstruction with two source candidates and a binary graph cut."""
    def __init__(self):
        super().__init__()
        # Match the archived training initialization, including the RNG draws
        # for the original branches that are removed before optimization.
        self.inc_edg = SingleConv(1, 32)
        self.inc_ssd = SingleConv(1, 32)
        self.inc_cmk_1 = SingleConv(1, 32)
        self.inc_cmk_2 = SingleConv(1, 32)
        self.layer = DoubleConv(in_channels=96, out_channels=16, mid_channels=48)
        self.outc = OutConv(16, 1)
        self.cmk_net = CMKNet(icha=32, contrast_attribution=True)
        self.edg_net = EdgNet()
        self.ssd_net = SSDNet(inplanes=32, planes=32)
        self.c_loss = CMKLoss()
        self.e_loss = EdgLoss()
        self.d_loss = SSDLoss()
        self.f_loss = FusionLoss()
        self.outc = OutConv(16, 3)
        nn.init.zeros_(self.outc.conv.weight)
        nn.init.zeros_(self.outc.conv.bias)
        self.exposure_sobel = Sobelxy()
        conv = self.layer.double_conv[0]
        conv.weight = nn.Parameter(conv.weight.detach()[:, 32:64].contiguous())
        conv.in_channels = 32
        del self.inc_edg, self.inc_ssd, self.edg_net, self.ssd_net, self.e_loss, self.d_loss

    def forward(self, img1, img2):
        features, aux = self.cmk_net(self.inc_cmk_1(img1), self.inc_cmk_2(img2))
        coefficients = self.outc(self.layer(features))
        return discrete_source_band(img1, img2, coefficients), None, aux, None

    def _closs(self, x, y, pred):
        def local_mean(img):
            return F.avg_pool2d(F.pad(img, (1, 1, 1, 1), mode='replicate'), 3, stride=1)
        return F.mse_loss(pred[:, :1], x-local_mean(x)) + F.mse_loss(pred[:, 1:], y-local_mean(y))

    def _floss(self, x, y, fused):
        return band_information_loss(x, y, fused)
