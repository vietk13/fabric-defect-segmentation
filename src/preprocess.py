"""Tiền/hậu xử lý chỉ dùng numpy + OpenCV, để API không phải cài PyTorch."""
import cv2
import numpy as np


def texture_residual(img):
    """Kênh phụ (ý tưởng riêng): bỏ nền dệt tuần hoàn, giữ phần bất thường.

    Vải dệt là hoạ tiết lặp nên năng lượng dồn vào ít đỉnh phổ. Ta chặn các đỉnh
    vượt trội so với trung bình cục bộ của log-phổ rồi biến đổi ngược: sợi đều biến
    mất, còn lỗi (không tuần hoàn) ở lại.
    """
    x = img.astype(np.float32)
    x = x - cv2.blur(x, (63, 63))
    spec = np.fft.rfft2(x)
    mag = np.log1p(np.abs(spec)).astype(np.float32)
    peak = mag - cv2.blur(mag, (31, 31))
    spec[peak > 1.5] = 0
    res = np.fft.irfft2(spec, s=x.shape).astype(np.float32)
    res = cv2.GaussianBlur(res, (0, 0), 1.0)
    return np.clip(res / (res.std() + 1e-6) / 4.0, -2, 2)


def to_input(img, residual=None):
    """uint8 HxW -> float32 CxHxW, chuẩn hoá theo từng ảnh (vải sáng/tối khác nhau)."""
    x = img.astype(np.float32)
    x = np.clip((x - x.mean()) / (x.std() + 1e-6), -5, 5)
    return x[None] if residual is None else np.stack([x, residual])


def pad32(x):
    h, w = x.shape[-2:]
    return np.pad(x, ((0, 0), (0, -h % 32), (0, -w % 32)), mode="reflect")


def prepare(img, residual=False):
    """Ảnh xám uint8 -> tensor 1xCxHxW sẵn sàng đưa vào mạng."""
    return pad32(to_input(img, texture_residual(img) if residual else None))[None].astype(np.float32)


def postprocess(prob, thr, min_area=0):
    """prob uint8 0..255 -> mask 0/1, bỏ cụm nhỏ hơn min_area pixel."""
    m = (prob >= int(round(thr * 255))).astype(np.uint8)
    if min_area > 0 and m.any():
        _, lab, st, _ = cv2.connectedComponentsWithStats(m)
        keep = np.r_[0, (st[1:, cv2.CC_STAT_AREA] >= min_area)].astype(np.uint8)
        m = keep[lab]
    return m


def group(mask, k=15):
    """Gộp các cụm cách nhau dưới ~15 px thành một lỗi. Trả về (số nhãn, bản đồ nhãn)."""
    return cv2.connectedComponents(cv2.dilate(mask, np.ones((k, k), np.uint8)))
