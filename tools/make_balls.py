#!/usr/bin/env python3
"""'똑' 손글씨 이미지 3장을 동그란 공 텍스처(정사각 PNG, 원 안에 글자가 다 들어가게)로 다듬는다.

- 배경색을 배경 픽셀에서 뽑아 평평하게 펴고(그라데이션·JPEG 노이즈 제거), 글자만 알파로 남긴다.
- 글자의 무게중심을 텍스처 중앙에 두고, 어떤 각도로 굴려도 원 밖으로 나가지 않도록
  가장 먼 글자 픽셀이 반지름의 0.86배 안에 오도록 크기를 맞춘다.
- 입체 광택·그림자는 웹앱이 매 프레임 그리므로 텍스처에는 넣지 않는다(공이 굴러도 빛은 고정).
"""
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets"
OUT.mkdir(parents=True, exist_ok=True)

# 원본 손글씨 사진 3장. 저장소에는 결과물(assets/tok-*.png)만 들어 있다.
# 사용: python3 tools/make_balls.py /사진이_있는_폴더
BASE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path("/workspace/attachments/2026-12-09")

SRC = {
    "tok-a": "1000023310-0f67a90683664007a39820f8fa2ba539.jpg",  # 핑크 바탕 + 파란 '똑'
    "tok-b": "1000023311-1e60909adf294db5af61c12c8acd6d70.jpg",  # 노랑 바탕 + 핑크 '똑'
    "tok-c": "1000023312-a862089e955a46039130b172ea944b15.jpg",  # 파랑 바탕 + 노란 '똑'
}
SIZE = 512
FIT = 0.86  # 원 지름 대비 글자 지름


def dominant_bg(arr):
    """가장자리 띠에서 배경색을 뽑는다(중앙값: 그라데이션이 있어도 가운데값)."""
    h, w, _ = arr.shape
    band = 10
    edge = np.concatenate([
        arr[:band].reshape(-1, 3), arr[-band:].reshape(-1, 3),
        arr[:, :band].reshape(-1, 3), arr[:, -band:].reshape(-1, 3),
    ])
    return np.median(edge, axis=0)


def build(name, src):
    path = Path(src) if Path(src).is_absolute() else BASE / src
    if not path.exists():
        raise SystemExit(f"원본 사진을 찾지 못했어요: {path}\n사용법: python3 tools/make_balls.py <사진 폴더>")
    im = Image.open(path).convert("RGB")
    a = np.asarray(im).astype(np.float64)
    bg = dominant_bg(a)

    # 배경에서 가장 먼 색(글자색)을 찾는다
    d = np.linalg.norm(a - bg, axis=2)
    letter = np.median(a[d > np.percentile(d, 99.0)], axis=0)

    # 배경→글자 방향으로 색을 사영해 알파를 얻는다
    v = letter - bg
    alpha = ((a - bg) @ v) / float(v @ v)
    alpha = np.clip((alpha - 0.28) / 0.46, 0.0, 1.0)

    # 잔점·가장자리 노이즈 제거 (구성요소 면적 필터 + 살짝 부드럽게)
    solid = alpha > 0.5
    lab, n = ndimage.label(solid)
    keep = np.zeros_like(solid)
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() >= solid.sum() * 0.02:
            keep |= m
    # 남은 구성요소 안쪽만 살리고, 바깥 잔점은 알파에서 지운다
    grown = ndimage.binary_dilation(keep, iterations=2)
    alpha = np.where(grown, alpha, 0.0)

    # 가로 변화(가장자리)는 살짝만 부드럽게
    alpha = np.clip(alpha, 0, 1)

    ys, xs = np.nonzero(alpha > 0.5)
    wgt = alpha[alpha > 0.5]
    cy = (ys * wgt).sum() / wgt.sum()
    cx = (xs * wgt).sum() / wgt.sum()

    # 무게중심에서 가장 먼 글자 픽셀까지의 거리
    yy, xx = np.nonzero(alpha > 0.25)
    rmax = np.max(np.hypot(xx - cx, yy - cy))

    # 글자만 잘라 512 텍스처에 맞춘다
    target_r = SIZE * 0.5 * FIT
    scale = target_r / rmax

    # 알파 마스크를 텍스처 좌표로 리샘플
    mask_img = Image.fromarray((alpha * 255).astype(np.uint8), "L")
    new_w = int(round(a.shape[1] * scale))
    new_h = int(round(a.shape[0] * scale))
    mask_big = mask_img.resize((new_w, new_h), Image.LANCZOS)

    # 배경은 평평하게, 글자는 손글씨 느낌의 결을 남기기 위해 원본을 배경 제거해 재구성
    a_flat = np.empty_like(a)
    a_flat[:] = bg
    # 원본 픽셀에서 배경 성분을 뺀 만큼만 남긴다(잉크 결 유지)
    ink = a - bg * (1.0 - alpha[..., None])
    a_flat = np.clip(ink, 0, 255)

    rgb_big = Image.fromarray(a_flat.astype(np.uint8), "RGB").resize((new_w, new_h), Image.LANCZOS)
    rgb_big.putalpha(mask_big)

    canvas = Image.new("RGBA", (SIZE, SIZE), tuple(bg.round().astype(int)) + (255,))
    ox = int(round(SIZE / 2 - cx * scale))
    oy = int(round(SIZE / 2 - cy * scale))
    canvas.alpha_composite(rgb_big, (ox, oy))

    # 공 모양으로 오려 둔다(4배 슈퍼샘플로 가장자리 매끄럽게). 앱은 이 PNG를 그대로 그린다.
    SS = 4
    disc = Image.new("L", (SIZE * SS, SIZE * SS), 0)
    d = ImageDraw.Draw(disc)
    d.ellipse((0, 0, SIZE * SS - 1, SIZE * SS - 1), fill=255)
    disc = disc.resize((SIZE, SIZE), Image.LANCZOS)
    r_, g_, b_, a_ = canvas.split()
    canvas.putalpha(Image.fromarray(
        (np.asarray(a_, dtype=np.float64) * np.asarray(disc, dtype=np.float64) / 255.0).astype(np.uint8), "L"))

    out = OUT / f"{name}.png"
    canvas.save(out, optimize=True)
    print(f"{name}: bg={bg.round().astype(int).tolist()} letter={letter.round().astype(int).tolist()} "
          f"rmax={rmax:.1f} scale={scale:.3f} -> {out} ({out.stat().st_size/1024:.0f}KB)")


if __name__ == "__main__":
    for n, s in SRC.items():
        build(n, s)
