"""線の中心線（1 本のつながった曲線）を作る。

座標は mm。コイルの軸が Z、最内層の巻き始めの線の中心が z = 0。

巻き方：
  1 層目は下から上、2 層目は上から下…と、回る向きを変えずに折り返す（通常の整列巻き）。
  層が変わるところでは、巻き半径をなめらかに 1 段ぶん広げながら、上下の進む向きを反転する。
  乗り移りの区間は折り返し点の前後に半分ずつ振り分けるので、総巻数は指定どおりになる。

引き出し線は次の 3 通り：
  axial      それぞれの端から軸方向へ（最終層が上で終われば上、下で終われば下）
  same_side  両方とも下へ（端面が同じ平面にそろう）
  horizontal 軸と直角の方向へ
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .params import CoilInputError, CoilParams, Issue, ceil_to

TRANSITION = math.radians(120)  # 層の乗り移りに使う角度
FLIP_HALF = math.radians(15)    # 上下の向きを反転する区間の半分
PTS_PER_TURN = 30               # 補間点の密度
BEND_RATIO = 1.0                # 引き出し線の曲げ半径 / 仕上がり線径


@dataclass
class Piece:
    """中心線の 1 区間。kind は spline / line / arc。"""
    kind: str
    pts: np.ndarray          # line は 2 点、arc は始点・中間点・終点、spline は通過点
    t0: np.ndarray | None = None
    t1: np.ndarray | None = None

    def reversed(self) -> "Piece":
        neg = lambda t: None if t is None else -t
        return Piece(self.kind, self.pts[::-1].copy(), neg(self.t1), neg(self.t0))


@dataclass
class CoilPath:
    pieces: list[Piece]
    pitch: float            # 1 巻きで軸方向に進む距離
    layer_pitch: float      # 層と層の、線の中心どうしの距離
    r_last: float
    winding_height: float   # 巻線部の高さ（皮膜込み）
    outer_diameter: float   # 巻線部の外径（皮膜込み）


def pitch_for(p: CoilParams, scale: float = 1.0) -> float:
    """線はななめに走るので、軸方向のピッチは線の間隔より少し大きくする必要がある。
    最内層（いちばん傾きが大きい）で指定の隙間を守れる値。"""
    w, c = p.spacing * scale, 2 * math.pi * p.r_first
    return w * c / math.sqrt(c * c - w * w)


class _Winding:
    """巻線部分：角度 a に対する半径 r(a) と高さ z(a)"""

    def __init__(self, p: CoilParams, pitch: float, layer_pitch: float):
        self.r1, self.lp = p.r_first, layer_pitch
        self.s = pitch / (2 * math.pi)
        self.per = 2 * math.pi * p.turns_per_layer
        self.end = 2 * math.pi * p.total_turns
        self.m = p.layers
        self.turn_pts = [self.per * j for j in range(1, p.layers)]

    def rz(self, a):
        """r, z と、その角度での微分"""
        a = np.asarray(a, float)
        r, dr = np.full(a.shape, self.r1), np.zeros(a.shape)
        for aj in self.turn_pts:
            u = np.clip((a - aj) / TRANSITION + 0.5, 0, 1)
            r += self.lp * u ** 3 * (10 - 15 * u + 6 * u * u)
            dr += self.lp * 30 * u * u * (1 - u) ** 2 / TRANSITION
        j = np.clip(np.floor(a / self.per), 0, self.m - 1)
        sign = np.where(j % 2 == 0, 1.0, -1.0)
        b = a - j * self.per
        z = self.s * np.where(sign > 0, b, self.per - b)
        dz = self.s * sign
        for i, aj in enumerate(self.turn_pts):
            q = 1.0 if i % 2 == 0 else -1.0       # 山（上端）なら +1、谷（下端）なら -1
            t = a - aj
            near = np.abs(t) < FLIP_HALF
            peak = self.s * self.per if q > 0 else 0.0
            z = np.where(near, peak - q * self.s * (t * t + FLIP_HALF ** 2) / (2 * FLIP_HALF), z)
            dz = np.where(near, -q * self.s * t / FLIP_HALF, dz)
        return r, z, dr, dz

    def xyz(self, a):
        r, z, _, _ = self.rz(a)
        return np.stack([r * np.cos(a), r * np.sin(a), z], -1)

    def tangent(self, a):
        r, _, dr, dz = self.rz(a)
        v = np.array([dr * math.cos(a) - r * math.sin(a), dr * math.sin(a) + r * math.cos(a), dz])
        return v / np.linalg.norm(v)

    def breaks(self):
        """区間の切れ目。乗り移りは 1 区間、らせんは 1 巻き以下ずつ。"""
        marks = [0.0]
        for aj in self.turn_pts:
            marks += [aj - TRANSITION / 2, aj + TRANSITION / 2]
        marks.append(self.end)
        out = [0.0]
        for a, b in zip(marks, marks[1:]):
            n = max(1, math.ceil((b - a) / (2 * math.pi) - 1e-6))
            out += [a + (b - a) * i / n for i in range(1, n + 1)]
        return out

    def pieces(self):
        out = []
        br = self.breaks()
        for a, b in zip(br, br[1:]):
            n = max(6, math.ceil((b - a) / (2 * math.pi) * PTS_PER_TURN))
            out.append(Piece("spline", self.xyz(np.linspace(a, b, n + 1)), self.tangent(a), self.tangent(b)))
        return out


class _Lead:
    """コイルの端から外へ向かって描く引き出し線"""

    def __init__(self, pos, direction):
        self.p, self.d = np.asarray(pos, float), np.asarray(direction, float)
        self.pieces: list[Piece] = []

    def line(self, length):
        q = self.p + self.d * length
        self.pieces.append(Piece("line", np.array([self.p, q])))
        self.p = q

    def bend(self, new_dir, rb):
        """今の向きから new_dir へ、半径 rb の円弧で曲げる"""
        nd = np.asarray(new_dir, float)
        ang = math.acos(float(np.clip(self.d @ nd, -1, 1)))
        if ang < 1e-6:
            return
        n = nd - (nd @ self.d) * self.d
        n /= np.linalg.norm(n)
        at = lambda f: self.p + rb * (math.sin(f) * self.d + (1 - math.cos(f)) * n)
        pts = np.array([at(0), at(ang / 2), at(ang)])
        self.pieces.append(Piece("arc", pts))
        self.p, self.d = pts[2], nd

    def bend_on_cylinder(self, rb, zsign):
        """巻いた円筒の面に沿ったまま軸方向へ曲げる（外側の層に近づかない）"""
        r = math.hypot(self.p[0], self.p[1])
        a0, z0 = math.atan2(self.p[1], self.p[0]), self.p[2]
        turn = 1.0 if self.p[0] * self.d[1] - self.p[1] * self.d[0] > 0 else -1.0
        al = math.atan2(self.d[2] * zsign, math.hypot(self.d[0], self.d[1]))
        f = np.linspace(al, math.pi / 2, 13)
        a = a0 + turn * rb * (np.sin(f) - math.sin(al)) / r
        z = z0 + zsign * rb * (math.cos(al) - np.cos(f))
        pts = np.stack([r * np.cos(a), r * np.sin(a), z], -1)
        self.pieces.append(Piece("spline", pts, self.d, np.array([0, 0, zsign])))
        self.p, self.d = pts[-1], np.array([0.0, 0.0, zsign])


def _unit_xy(v):
    u = np.array([v[0], v[1], 0.0])
    return u / np.linalg.norm(u)


def build_path(p: CoilParams, scale: float = 1.0) -> CoilPath:
    """中心線を作る。scale は隙間の微調整用（線の間隔を何倍にするか）。"""
    D, w = p.outer_wire_d, p.spacing * scale
    pitch = pitch_for(p, scale)
    wind = _Winding(p, pitch, w)
    r_last = p.r_first + w * (p.layers - 1)
    z_top = pitch * (p.turns_per_layer if p.layers > 1 else p.total_turns)
    up = p.layers % 2 == 1                      # 最終層が上向きに終わるか
    rb, L = BEND_RATIO * D, p.lead_length
    z_lo, z_hi, r_out = -D / 2 - L, z_top + D / 2 + L, r_last + D / 2 + L
    stub = 0.1 * D                              # 端に必ず残すまっすぐな長さ
    shortage = []                               # 引き出し線の長さの不足分

    def finish(lead, length):
        shortage.append(stub - length)
        lead.line(max(length, stub))

    def clear_of_turn(r):
        """接線方向に進んで、自分の層から間隔 w だけ離れるまでの距離"""
        return math.sqrt(2 * r * w + w * w)

    start = _Lead(wind.xyz(0.0), -wind.tangent(0.0))
    end = _Lead(wind.xyz(wind.end), wind.tangent(wind.end))

    # --- 巻き始め ---
    if p.lead_style != "horizontal":
        start.bend_on_cylinder(rb, -1.0)
        finish(start, start.p[2] - z_lo)
    elif p.layers == 1:
        h = _unit_xy(start.d)
        start.line(clear_of_turn(p.r_first))
        start.bend(h, rb)
        finish(start, r_out - start.p @ h)
    else:                                       # 外側の層の下をくぐって外へ出す
        drop = max(2 * rb + stub, 1.15 * w)
        start.bend_on_cylinder(rb, -1.0)
        start.line(start.p[2] + drop - rb)
        h = _unit_xy(start.p)
        start.bend(h, rb)
        finish(start, r_out - start.p @ h)

    # --- 巻き終わり ---
    if p.lead_style == "horizontal":
        h = _unit_xy(end.d)
        end.line(clear_of_turn(r_last))
        end.bend(h, rb)
        finish(end, r_out - end.p @ h)
    elif p.lead_style == "same_side" and up:    # 外側へ逃がしてから下へ
        end.line(clear_of_turn(r_last))
        end.bend([0, 0, -1.0], rb)
        finish(end, end.p[2] - z_lo)
    else:
        sgn = 1.0 if up else -1.0
        end.bend_on_cylinder(rb, sgn)
        finish(end, z_hi - end.p[2] if up else end.p[2] - z_lo)

    need = max(0.0, L + max(shortage))
    L_max = 100 * D + 10 * r_last
    if need > L + 1e-9 or L > L_max:
        msg = ("引き出し線を曲げるための長さが足りません" if need > L
               else "コイルの大きさに対して引き出し線が長すぎます")
        raise CoilInputError("引き出し線が成り立ちません", [
            Issue("lead_length", msg, ceil_to(need), round(L_max, 2))])

    pieces = [q.reversed() for q in reversed(start.pieces)] + wind.pieces() + end.pieces
    return CoilPath(pieces, pitch, w, r_last, z_top + D, 2 * r_last + D)
