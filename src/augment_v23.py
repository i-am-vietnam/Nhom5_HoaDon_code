"""Tăng cường riêng cho tập huấn luyện Donut v2.3."""
from io import BytesIO
import random

import cv2
import numpy as np
from PIL import Image

from .config import SEED
from .prepare_data import write_new


def augment(image, rng):
    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    noise = np.random.default_rng(rng.getrandbits(64))
    corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    offsets = noise.uniform(-.045, .045, (4, 2)) * [w, h]
    rotation = cv2.getRotationMatrix2D((w/2, h/2), rng.uniform(-8, 8), 1)
    dest = cv2.transform((corners+offsets)[None], rotation)[0]
    scale = min(1., (w-1)/np.ptp(dest[:, 0]), (h-1)/np.ptp(dest[:, 1]))
    dest = ((dest-(dest.min(0)+dest.max(0))/2)*scale + [(w-1)/2, (h-1)/2]).astype(np.float32)
    rgb = cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(corners, dest), (w, h),
                              borderValue=(255, 255, 255))
    if rng.random() < .2:
        grid = np.zeros((8, 6, 2), np.float32)
        grid[1:-1, 1:-1] = noise.uniform(-.006, .006, (6, 4, 2))*[w, h]
        shift = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        shift[:, :, 0] += np.arange(w, dtype=np.float32)
        shift[:, :, 1] += np.arange(h, dtype=np.float32)[:, None]
        rgb = cv2.remap(rgb, shift, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    pixels = ((rgb.astype(np.float32)-128)*rng.uniform(.7, 1.3)+128)*rng.uniform(.7, 1.3)
    if rng.random() < .25:
        mask = np.zeros((h, w), np.float32)
        cv2.ellipse(mask, (rng.randrange(w), rng.randrange(h)), (max(1, w//9), max(1, h//4)),
                    rng.uniform(-55, 55), 0, 360, rng.uniform(.4, .85), -1)
        alpha = cv2.GaussianBlur(mask, (0, 0), max(1, min(w, h)/25))[:, :, None]
        pixels += (255-pixels)*alpha
    if rng.random() < .2:
        x = np.linspace(-1, 1, w, dtype=np.float32)
        y = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
        shadow = np.clip(.5 + rng.choice([-1, 1])*x + rng.uniform(-1, 1)*y, 0, 1)
        pixels *= (1-rng.uniform(.2, .5)*shadow[:, :, None])
    if rng.random() < .2:
        pixels += noise.standard_normal(pixels.shape, dtype=np.float32)*rng.uniform(3, 12)
    rgb = pixels.clip(0, 255).astype(np.uint8)
    if rng.random() < .3:
        k = rng.choice([3, 5, 7])
        if rng.random() < .5:
            rgb = cv2.GaussianBlur(rgb, (k, k), rng.uniform(.6, 1.6))
        else:
            kernel = np.zeros((k, k), np.float32)
            kernel[k//2] = 1/k
            rgb = cv2.filter2D(rgb, -1, rng.choice([kernel, kernel.T]))
    if rng.random() < .3:
        ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, rng.randint(40, 90)])
        if not ok:
            raise ValueError("Lỗi nén JPEG.")
        rgb = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def examples(root, folder, keys):
    rng = random.Random(SEED)
    for i, key in enumerate(rng.sample(keys, 12), 1):
        buf = BytesIO()
        with Image.open(folder/key) as image:
            augment(image, rng).save(buf, "JPEG", quality=94)
        write_new(root/f"results/aug_v23/{i:02}.jpg", buf.getvalue())
