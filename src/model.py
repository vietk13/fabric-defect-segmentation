"""U-Net nhẹ: encoder MobileNetV2 (ImageNet) + decoder tự viết."""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS_URL = ("https://github.com/huggingface/pytorch-image-models/releases/download/"
               "v0.1-weights/mobilenetv2_100_ra-b33bc2c4.pth")


def conv_block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                         nn.ReLU(inplace=True))


class Up(nn.Module):
    def __init__(self, i, skip, o):
        super().__init__()
        self.conv = nn.Sequential(conv_block(i + skip, o), conv_block(o, o))

    def forward(self, x, skip):
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(torch.cat([x, skip], 1))


class FabricUNet(nn.Module):
    """Vào: B x C x H x W (H, W chia hết cho 32). Ra: logit B x 1 x H x W."""

    def __init__(self, in_chans=1, pretrained=True):
        super().__init__()
        self.encoder = timm.create_model("mobilenetv2_100", features_only=True,
                                         in_chans=in_chans, pretrained=False)
        if pretrained:
            self._load_imagenet(in_chans)
        c = self.encoder.feature_info.channels()  # [16, 24, 32, 96, 320]
        self.stem = conv_block(in_chans, 8)       # nhánh full-res giữ chi tiết lỗi vài pixel
        self.up4 = Up(c[4], c[3], 96)
        self.up3 = Up(96, c[2], 48)
        self.up2 = Up(48, c[1], 32)
        self.up1 = Up(32, c[0], 24)
        self.up0 = conv_block(24 + 8, 16)         # full-res: chỉ 1 conv để nhẹ trên CPU
        self.head = nn.Conv2d(16, 1, 1)
        nn.init.constant_(self.head.bias, -4.0)   # lỗi rất hiếm: khởi tạo xác suất thấp

    def _load_imagenet(self, in_chans):
        sd = torch.hub.load_state_dict_from_url(WEIGHTS_URL, map_location="cpu")
        w = sd["conv_stem.weight"].sum(1, keepdim=True)   # RGB -> xám
        sd["conv_stem.weight"] = w.repeat(1, in_chans, 1, 1) / in_chans
        own = self.encoder.state_dict()
        sd = {k: v for k, v in sd.items() if k in own}
        missing = [k for k in own if k not in sd]
        assert not missing, f"thiếu trọng số encoder: {missing[:3]}"
        self.encoder.load_state_dict(sd)

    def forward(self, x):
        f1, f2, f3, f4, f5 = self.encoder(x)
        y = self.up4(f5, f4)
        y = self.up3(y, f3)
        y = self.up2(y, f2)
        y = self.up1(y, f1)
        y = F.interpolate(y, scale_factor=2.0, mode="nearest")
        y = self.up0(torch.cat([y, self.stem(x)], 1))
        return self.head(y)


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = FabricUNet(in_chans=ck["in_chans"], pretrained=False)
    model.load_state_dict(ck["model"])
    return model.eval(), ck
