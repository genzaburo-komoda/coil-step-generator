"""線どうしの重なりの検査。

中心線を細かい点に分け、「線に沿っては離れているのに空間では近い」点の組を探し、
その近くで曲線どうしの最短距離を求める。管の半径は一定なので、
  中心線どうしの最短距離 − 仕上がり線径 ＝ 皮膜の表面どうしの隙間
となる。曲げ半径が線の半径より大きいことも合わせて確かめれば、管が自分自身と重ならないと言える。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Clearance:
    center_distance: float   # 中心線どうしの最短距離
    min_bend_radius: float   # 中心線の最小の曲げ半径


def _hermite(P, T, h, i, u):
    """点 i と i+1 の間（u = 0..1）を 3 次式でつないだ位置と微分"""
    a, b, ta, tb = P[i], P[i + 1], T[i] * h[i, None], T[i + 1] * h[i, None]
    u = u[:, None]
    pos = (2*u**3 - 3*u**2 + 1) * a + (u**3 - 2*u**2 + u) * ta + (3*u**2 - 2*u**3) * b + (u**3 - u**2) * tb
    der = (6*u**2 - 6*u) * a + (3*u**2 - 4*u + 1) * ta + (6*u - 6*u**2) * b + (3*u**2 - 2*u) * tb
    return pos, der


def measure(P: np.ndarray, T: np.ndarray, spacing: float) -> Clearance:
    """P: 中心線上の点、T: そこでの単位接線、spacing: 守りたい中心間距離"""
    h = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(h)])

    dT = np.linalg.norm(np.diff(T, axis=0), axis=1)
    with np.errstate(divide="ignore"):
        bend = float(np.min(np.where(dT > 1e-9, h / np.maximum(dT, 1e-12), np.inf)))

    pairs = cKDTree(P).query_pairs(spacing + float(h.max()), output_type="ndarray")
    apart = 1.8 * spacing                       # 線に沿ってこれ以上離れていれば「別の場所」とみなす
    far = np.abs(s[pairs[:, 0]] - s[pairs[:, 1]]) > apart
    pairs = pairs[far]
    if len(pairs) == 0:
        return Clearance(float("inf"), bend)

    # 最短距離になる位置を、曲線上で少しずつ動かして探す（ガウス・ニュートン法）
    total, best = s[-1], np.inf
    for block in np.array_split(pairs, max(1, len(pairs) // 200_000)):
        x, y = s[block[:, 0]].copy(), s[block[:, 1]].copy()
        reach = float(h.max())
        x0, y0 = x.copy(), y.copy()
        for _ in range(5):
            i = np.clip(np.searchsorted(s, x, "right") - 1, 0, len(h) - 1)
            j = np.clip(np.searchsorted(s, y, "right") - 1, 0, len(h) - 1)
            A, dA = _hermite(P, T, h, i, (x - s[i]) / h[i])
            B, dB = _hermite(P, T, h, j, (y - s[j]) / h[j])
            dA, dB = dA / h[i, None], dB / h[j, None]
            r = A - B
            # 動かすうちに同じ場所へ寄ってしまった組は数えない
            dist = np.where(np.abs(x - y) > apart, (r * r).sum(1), np.inf)
            best = min(best, float(np.sqrt(dist.min())))
            aa, bb, ab = (dA * dA).sum(1), (dB * dB).sum(1), (dA * dB).sum(1)
            ra, rb = (r * dA).sum(1), (r * dB).sum(1)
            lam = 1e-3                          # 平行な線では解が 1 つに決まらないため、小さな値を足す
            det = (aa + lam) * (bb + lam) - ab * ab
            dx = (-(bb + lam) * ra + ab * rb) / det
            dy = ((aa + lam) * rb - ab * ra) / det
            x = np.clip(x + dx, np.maximum(x0 - reach, 0), np.minimum(x0 + reach, total))
            y = np.clip(y + dy, np.maximum(y0 - reach, 0), np.minimum(y0 + reach, total))
    return Clearance(best, bend)
