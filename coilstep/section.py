"""軸の断面（円、または角を丸めた四角）に沿った位置の計算。

上から見た線の道すじは「直線部」と「角の円弧」の並びで、外側の層はそれを外へ平行にずらしたもの。
円は、直線部がなく 360° の円弧が 1 つだけの場合として扱う。

u：最内層（ずらし量 d = 0）の線の中心に沿って測った距離。+X 側の辺の中央（円なら角度 0）が u = 0 で、
   +Y へ向かって反時計回りに増える。何周しても増え続ける。
"""
from __future__ import annotations

import math

import numpy as np


class Section:
    def __init__(self, straight_x: float, straight_y: float, r: float):
        self.hx, self.hy, self.r = hx, hy, _ = straight_x / 2, straight_y / 2, r
        q, o = math.pi / 2, (0.0, 0.0)
        # 区間ごとに（長さ, 円弧の中心または直線の始点の基準, 基準の動く向き, 法線の始めの角度, 曲がる角度）
        if hx < 1e-9 * r and hy < 1e-9 * r:
            segs = [(4 * q * r, o, o, 0.0, 4 * q)]
        else:
            c = [(hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy)]
            segs = [(hy, (hx, 0.0), (0.0, 1.0), 0.0, 0.0), (q * r, c[0], o, 0.0, q),
                    (2 * hx, c[0], (-1.0, 0.0), q, 0.0), (q * r, c[1], o, q, q),
                    (2 * hy, c[1], (0.0, -1.0), 2 * q, 0.0), (q * r, c[2], o, 2 * q, q),
                    (2 * hx, c[2], (1.0, 0.0), 3 * q, 0.0), (q * r, c[3], o, 3 * q, q),
                    (hy, c[3], (0.0, 1.0), 4 * q, 0.0)]
            segs = [s for s in segs if s[0] > 1e-9 * r]
        self.len = np.array([s[0] for s in segs])
        self.base = np.array([s[1] for s in segs], float)
        self.move = np.array([s[2] for s in segs], float)
        self.a0 = np.array([s[3] for s in segs])
        self.turn = np.array([s[4] for s in segs])
        self.edge = np.concatenate([[0.0], np.cumsum(self.len)])
        self.total = float(self.edge[-1])

    @property
    def is_round(self) -> bool:
        return len(self.len) == 1

    def length(self, d: float) -> float:
        """d だけ外にずらした道すじの 1 周の長さ"""
        return self.total + 2 * math.pi * d

    def _locate(self, u):
        v = u - np.floor(u / self.total) * self.total
        i = np.clip(np.searchsorted(self.edge, v, "right") - 1, 0, len(self.len) - 1)
        return i, v - self.edge[i]

    def at(self, u, d):
        """位置 (x, y)、進む向き、外向きの法線"""
        u, d = np.broadcast_arrays(np.asarray(u, float), np.asarray(d, float))
        i, v = self._locate(u)
        a = self.a0[i] + self.turn[i] * v / self.len[i]
        n = np.stack([np.cos(a), np.sin(a)], -1)
        t = np.stack([-np.sin(a), np.cos(a)], -1)
        k = self.base[i] + self.move[i] * v[..., None]
        return k + (self.r + d)[..., None] * n, t, n

    def arc(self, u, d: float):
        """u = 0 から、d だけ外にずらした道すじに沿った長さ"""
        u = np.asarray(u, float)
        cum = np.concatenate([[0.0], np.cumsum(self.len + self.turn * d)])
        lap = np.floor(u / self.total)
        return lap * cum[-1] + np.interp(u - lap * self.total, self.edge, cum)

    def arc_inverse(self, s, d: float):
        s = np.asarray(s, float)
        cum = np.concatenate([[0.0], np.cumsum(self.len + self.turn * d)])
        lap = np.floor(s / cum[-1])
        return lap * self.total + np.interp(s - lap * cum[-1], cum, self.edge)

    def joints(self, a: float, b: float) -> list[float]:
        """区間 (a, b) の内側にある、直線部と円弧の境目（円にはない）"""
        if self.is_round:
            return []
        tol = 1e-7 * self.total
        laps = np.arange(math.floor(a / self.total), math.ceil(b / self.total) + 1) * self.total
        # u = 0 は、ふつうは辺の途中なので境目ではない（Y 方向の直線部がないときだけ境目になる）
        edge = self.edge[1:] if self.turn[-1] != 0 else self.edge[1:-1]
        u = np.sort((laps[:, None] + edge).ravel())
        return [float(x) for x in u if a + tol < x < b - tol]

    def is_straight(self, u: float) -> bool:
        return bool(self.turn[self._locate(np.asarray(u, float))[0]] == 0)

    def straight_ahead(self, u: float, sign: float) -> float:
        """u から sign の向きに進んだとき、直線部があとどれだけ続くか"""
        if not self.is_straight(u + sign * 2e-7 * self.total):
            return 0.0
        if sign > 0:
            return self.joints(u, u + self.total)[0] - u
        return u - self.joints(u - self.total, u)[-1]

    def reach(self, direction, d: float) -> float:
        """原点から direction の向きに、道すじがどこまで張り出すか"""
        return self.hx * abs(direction[0]) + self.hy * abs(direction[1]) + self.r + d
