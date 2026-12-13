"""線の中心線（1 本のつながった曲線）を作る。

座標は mm。コイルの軸が Z、最内層の巻き始めの線の中心が z = 0。

巻き方：
  1 層目は下から上、2 層目は上から下…と、回る向きを変えずに折り返す（通常の整列巻き）。
  次の層は前の層が終わった高さから始まるので、層ごとに巻数が違ってもよい（外側ほど少なく）。
  層が変わるところでは、なめらかに 1 段ぶん外へ移りながら、上下の進む向きを反転する。
  乗り移りの区間は折り返し点の前後に半分ずつ振り分けるので、巻数は指定どおりになる。

引き出し線は次の 3 通り：
  axial      それぞれの端から軸方向へ（最終層が上向きに終われば上、下向きなら下）
  same_side  両方とも下へ（端面が同じ平面にそろう）
  parallel   巻線の端から、巻いていた向きのまままっすぐ（軸と直角）
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from .params import CoilInputError, CoilParams, Issue, ceil_to
from .section import Section

TRANSITION = 1 / 3       # 層の乗り移りに使う長さ / 1 周の長さ
FLIP_HALF = 1 / 8        # 上下の向きを反転する区間の半分 / 乗り移りの長さ
PTS_PER_TURN = 30        # 円弧 360° あたりの補間点の数
BEND_RATIO = 1.0         # 引き出し線の曲げ半径 / 仕上がり線径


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
    winding: list[Piece]    # そのうち巻線部分
    pitch: float            # 1 巻きで軸方向に進む距離
    layer_pitch: float      # 層と層の、線の中心どうしの距離
    winding_height: float   # 巻線部の高さ（皮膜込み）
    outer_size: tuple[float, float]   # 巻線部の外形 X・Y（皮膜込み）


def pitch_for(p: CoilParams, scale: float = 1.0) -> float:
    """線はななめに走るので、軸方向のピッチは線の間隔より少し大きくする必要がある。
    最内層（いちばん傾きが大きい）で指定の隙間を守れる値。"""
    w, c = p.spacing * scale, p.first_turn_length
    return w * c / math.sqrt(c * c - w * w)


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _xyz(xy, z):
    return np.concatenate([xy, np.broadcast_to(np.asarray(z, float)[..., None], xy.shape[:-1] + (1,))], -1)


class _Winding:
    """巻線部分。層ごとの一定の傾きの区間と、層の乗り移りの区間をつなぐ。"""

    def __init__(self, p: CoilParams, pitch: float, layer_pitch: float):
        self.sec = sec = Section(*p.straight, p.r_first)
        self.lp = layer_pitch
        self.pieces: list[Piece] = []
        turns = p.turns
        ends = np.cumsum(turns) * sec.total       # 各層の終わりの u
        u, z = 0.0, 0.0
        for j, stop in enumerate(map(float, ends)):
            more = j < len(turns) - 1
            d, up = layer_pitch * j, 1.0 if j % 2 == 0 else -1.0
            if more:                              # 乗り移りの前半ぶん手前で止める
                stop = float(sec.arc_inverse(sec.arc(stop, d) - TRANSITION / 2 * sec.length(d), d))
            slope = up * pitch / sec.length(d)
            z = self._layer(u, stop, d, z, slope)
            u = stop
            if more:
                u, z = self._transition(u, d, z, slope, -up * pitch / sec.length(d + layer_pitch))
        self.start = (sec, 0.0, 0.0, 0.0, pitch / sec.length(0.0))
        self.end = (sec, u, d, z, slope)
        self.d_end = d

    def tangent(self, u, d, slope, dd=0.0):
        _, t, n = self.sec.at(u, d)
        return _unit(_xyz(t + np.asarray(dd)[..., None] * n, slope))

    def _layer(self, a, b, d, z, slope) -> float:
        """a から b まで、傾き一定で巻く。終わりの高さを返す。"""
        sec = self.sec
        marks = [a, *sec.joints(a, b), b]
        if sec.is_round:                          # 円は 1 巻き以下ずつに分ける
            marks = list(np.linspace(a, b, max(1, math.ceil((b - a) / sec.total - 1e-6)) + 1))
        s0 = sec.arc(a, d)
        for x, y in zip(marks, marks[1:]):
            line = sec.is_straight((x + y) / 2)
            n = 1 if line else max(6, math.ceil((y - x) / (2 * math.pi * sec.r) * PTS_PER_TURN))
            u = np.linspace(x, y, n + 1)
            pts = _xyz(sec.at(u, d)[0], z + slope * (sec.arc(u, d) - s0))
            self.pieces.append(Piece("line", pts) if line else
                               Piece("spline", pts, self.tangent(x, d, slope), self.tangent(y, d, slope)))
        return float(z + slope * (sec.arc(b, d) - s0))

    def _transition(self, u0, d0, z0, m0, m1) -> tuple[float, float]:
        """d0 から 1 段外へ移りながら、傾きを m0 から m1 に変える。終わりの u と高さを返す。

        道すじに沿った長さ σ を変数にとり、外へのずれ d(σ) と高さ z(σ) を決める。こうすると
        直線部と円弧の境目をまたいでも、線の向きが折れない。u は、円弧の所では外にいるほど
        ゆっくり進むので、積分して求める。"""
        sec, lp = self.sec, self.lp
        S = TRANSITION * (sec.length(d0) + sec.length(d0 + lp)) / 2
        F = FLIP_HALF * S

        def offset(s):
            x = s / S
            return d0 + lp * x ** 3 * (10 - 15 * x + 6 * x * x), lp * 30 * x * x * (1 - x) ** 2 / S

        def height(s):
            x = np.clip(s - (S / 2 - F), 0, 2 * F)          # 反転区間に入ってからの長さ
            z = (z0 + m0 * np.minimum(s, S / 2 - F) + m0 * x + (m1 - m0) * x * x / (4 * F)
                 + m1 * np.maximum(s - (S / 2 + F), 0))
            return z, m0 + (m1 - m0) * x / (2 * F)

        grid = np.linspace(0, S, 401)
        G = CubicSpline(grid, sec.r / (sec.r + offset(grid)[0])).antiderivative()   # 円弧での u の進み
        u, s = u0, 0.0
        for nxt in [*sec.joints(u0, u0 + sec.total), u0 + 2 * sec.total]:
            straight = sec.is_straight(u + 1e-6 * sec.total)
            if straight:
                e = s + (nxt - u)
            else:
                g = G(s) + (nxt - u)
                e = math.inf
                if g < G(S):
                    e = float(np.interp(g, G(grid), grid))
                    for _ in range(4):                      # 表から読んだ値を仕上げる
                        e -= float((G(e) - g) / G(e, 1))
            done = e >= S * (1 - 1e-9)
            e = min(e, S)
            n = max(6, math.ceil((e - s) / S * PTS_PER_TURN / 2))
            ss = np.linspace(s, e, n + 1)
            us = u + (ss - s if straight else G(ss) - G(s))
            if not done:
                us[-1] = nxt
            if e - s > 1e-9 * S:
                d, dd = offset(ss)
                z, m = height(ss)
                i = [0, -1]
                # 両端の向きは、境目のこの区間側から見たもの（境目の両側で一致する）
                t = self.tangent(us[i], d[i], m[i], dd[i])
                self.pieces.append(Piece("spline", _xyz(sec.at(us, d)[0], z), t[0], t[1]))
            u, s = float(us[-1]), e
            if done:
                break
        return u, float(height(np.array(S))[0])


class _Lead:
    """コイルの端から外へ向かって描く引き出し線。sign は u の増える向きなら +1。"""

    def __init__(self, end, sign):
        self.sec, self.u, self.off, z, slope = end
        self.sign = sign
        xy, t, _ = self.sec.at(self.u, self.off)
        self.p = np.array([*xy, z])
        self.d = sign * _unit(np.array([*t, slope]))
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
        n = _unit(nd - (nd @ self.d) * self.d)
        at = lambda f: self.p + rb * (math.sin(f) * self.d + (1 - math.cos(f)) * n)
        pts = np.array([at(0), at(ang / 2), at(ang)])
        self.pieces.append(Piece("arc", pts))
        self.p, self.d = pts[2], nd

    def bend_on_surface(self, rb, zsign):
        """巻いた面に沿ったまま軸方向へ曲げる（外側の層に近づかない）"""
        sec, d = self.sec, self.off
        al = math.asin(float(np.clip(self.d[2] * zsign, -1, 1)))
        s0, z0 = float(sec.arc(self.u, d)), self.p[2]
        u1 = float(sec.arc_inverse(s0 + self.sign * rb * (1 - math.sin(al)), d))
        cuts = sorted(abs(float(sec.arc(x, d)) - s0) for x in sec.joints(*sorted((self.u, u1))))
        marks = [al, *(math.asin(min(1.0, c / rb + math.sin(al))) for c in cuts), math.pi / 2]
        for a, b in zip(marks, marks[1:]):
            if b - a < 1e-6:
                continue
            f = np.linspace(a, b, max(5, math.ceil((b - a) / math.radians(8))) + 1)
            u = sec.arc_inverse(s0 + self.sign * rb * (np.sin(f) - math.sin(al)), d)
            xy, t, _ = sec.at(u, d)
            z = z0 + zsign * rb * (math.cos(al) - np.cos(f))
            tan = _xyz(self.sign * np.cos(f)[:, None] * t, zsign * np.sin(f))
            self.pieces.append(Piece("spline", _xyz(xy, z), tan[0], tan[-1]))
        self.p, self.d = self.pieces[-1].pts[-1], np.array([0.0, 0.0, zsign])


def needs_detour(p: CoilParams) -> bool:
    """巻き始めの線をまっすぐ外へ出すと、2 層目の線にぶつかるか"""
    n = p.turns
    return len(n) > 1 and n[0] - n[1] < 1 - 1e-9


def build_path(p: CoilParams, scale: float = 1.0, detour: bool | None = None) -> CoilPath:
    """中心線を作る。scale は隙間の微調整用（線の間隔を何倍にするか）。
    detour は、parallel の巻き始めの線を、巻線の下にくぐらせるか（省略時は自動）。"""
    D, w = p.outer_wire_d, p.spacing * scale
    wind = _Winding(p, pitch_for(p, scale), w)
    sec = wind.sec
    z = np.concatenate([q.pts[:, 2] for q in wind.pieces])
    up = len(p.turns) % 2 == 1                  # 最終層が上向きに終わるか
    rb, L = BEND_RATIO * D, p.lead_length
    z_lo, z_hi = -D / 2 - L, float(z.max()) + D / 2 + L
    stub = 0.1 * D                              # 端に必ず残すまっすぐな長さ
    shortage = []                               # 引き出し線の長さの不足分
    if detour is None:
        detour = needs_detour(p)

    def finish(lead, length):
        shortage.append(stub - length)
        lead.line(max(length, stub))

    def leave_turn(lead):
        """接線方向に、自分の層から間隔 w だけ離れるまで進む"""
        r = sec.r + lead.off
        lead.line(sec.straight_ahead(lead.u, lead.sign) + math.sqrt(2 * r * w + w * w))

    def finish_level(lead, h):
        """水平な向き h に曲げ、コイルの外形から L だけ出るまで伸ばす"""
        lead.bend(h, rb)
        finish(lead, sec.reach(h, wind.d_end) + D / 2 + L - lead.p @ h)

    start, end = _Lead(wind.start, -1.0), _Lead(wind.end, 1.0)

    if p.lead_style == "parallel":
        h0, h1 = (_unit(q.d * [1, 1, 0]) for q in (start, end))
        if detour:
            start.bend_on_surface(rb, -1.0)
            start.line(start.p[2] + max(2 * rb + stub, 1.3 * w) - rb)
        else:
            leave_turn(start)
        finish_level(start, h0)
        leave_turn(end)
        finish_level(end, h1)
    else:
        start.bend_on_surface(rb, -1.0)
        finish(start, start.p[2] - z_lo)
        if p.lead_style == "same_side" and up:  # 外側へ逃がしてから下へ
            leave_turn(end)
            end.bend([0, 0, -1.0], rb)
            finish(end, end.p[2] - z_lo)
        else:
            end.bend_on_surface(rb, 1.0 if up else -1.0)
            finish(end, z_hi - end.p[2] if up else end.p[2] - z_lo)

    need = max(0.0, L + max(shortage))
    L_max = 100 * D + 10 * sec.length(wind.d_end) / (2 * math.pi)
    if need > L + 1e-9 or L > L_max:
        msg = ("引き出し線を曲げるための長さが足りません" if need > L
               else "コイルの大きさに対して引き出し線が長すぎます")
        raise CoilInputError("引き出し線が成り立ちません", [
            Issue("lead_length", msg, ceil_to(need), round(L_max, 2))])

    pieces = [q.reversed() for q in reversed(start.pieces)] + wind.pieces + end.pieces
    size = tuple(2 * sec.reach(h, wind.d_end) + D for h in ((1, 0), (0, 1)))
    return CoilPath(pieces, wind.pieces, pitch_for(p, scale), w, float(z.max() - z.min()) + D, size)
