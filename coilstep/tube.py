"""中心線に沿った丸い管の面を、少ないデータで正確に作る。

OCC 標準の掃引（MakePipeShell）は面の制御点が非常に多くなり、STEP が 10 倍以上重くなる。
ここでは断面の円を有理 B-スプラインで厳密に表し、中心線の通過点ごとに置いた円を
長さ方向に 3 次で補間して面にする。まっすぐな区間は CAD の円筒面をそのまま使う。
"""
from __future__ import annotations

import math

import numpy as np
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.Geom import Geom_BSplineSurface, Geom_CylindricalSurface
from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt
from OCP.TColgp import TColgp_Array2OfPnt
from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal, TColStd_Array2OfReal
from scipy.interpolate import make_interp_spline

# 円を表す 9 個の制御点（正方形の頂点と辺の中点）とその重み
_H = math.sqrt(0.5)
_CIRCLE = np.array([(1, 0, 1), (1, 1, _H), (0, 1, 1), (-1, 1, _H), (-1, 0, 1),
                    (-1, -1, _H), (0, -1, 1), (1, -1, _H), (1, 0, 1)])


def stations(pc):
    """区間の通過点・弧長・単位接線・両端の曲率ベクトル"""
    if pc.kind == "arc":                     # 円弧は中心角から正確に計算
        a, m, b = pc.pts
        c = _arc_center(a, m, b)
        x = (a - c) / np.linalg.norm(a - c)
        n = np.cross(a - c, b - c)
        n /= np.linalg.norm(n)
        y, R = np.cross(n, x), np.linalg.norm(a - c)
        ang = math.atan2((b - c) @ y, (b - c) @ x)
        f = np.linspace(0, ang, max(4, math.ceil(ang / math.radians(12))) + 1)[:, None]
        P = c + R * (np.cos(f) * x + np.sin(f) * y)
        T = -np.sin(f) * x + np.cos(f) * y
        return P, R * f[:, 0], T, (c - P[0]) / R ** 2, (c - P[-1]) / R ** 2
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pc.pts, axis=0), axis=1))])
    if pc.kind == "line":
        t = (pc.pts[1] - pc.pts[0]) / s[-1]
        return pc.pts, s, np.array([t, t]), np.zeros(3), np.zeros(3)
    spl = make_interp_spline(s, pc.pts, 3, bc_type=([(1, pc.t0)], [(1, pc.t1)]))
    T, K = spl(s, 1), spl(s[[0, -1]], 2)
    return pc.pts, s, T / np.linalg.norm(T, axis=1)[:, None], K[0], K[1]


def _arc_center(a, b, c):
    u, v = b - a, c - a
    n = np.cross(u, v)
    return a + (np.cross(n, u) * (v @ v) + np.cross(v, n) * (u @ u)) / (2 * (n @ n))


def _transport(P, T, e0):
    """断面の向き e を、ねじれないように運ぶ（double reflection 法）"""
    out = [e0]
    for i in range(len(P) - 1):
        v1 = P[i + 1] - P[i]
        c1 = v1 @ v1
        r = out[-1] - 2 / c1 * (v1 @ out[-1]) * v1
        t = T[i] - 2 / c1 * (v1 @ T[i]) * v1
        v2 = T[i + 1] - t
        c2 = v2 @ v2
        if c2 > 1e-24:
            r = r - 2 / c2 * (v2 @ r) * v2
        r = r - (r @ T[i + 1]) * T[i + 1]
        out.append(r / np.linalg.norm(r))
    return np.array(out)


def frames(pieces):
    """全区間の断面の向き。区間の境目では前の区間の向きを引き継ぐ。"""
    out, e = [], None
    for pc in pieces:
        P, s, T, k0, k1 = stations(pc)
        if e is None:
            h = np.eye(3)[np.argmin(np.abs(T[0]))]
            e = h - (h @ T[0]) * T[0]
            e /= np.linalg.norm(e)
        E = _transport(P, T, e)
        e = E[-1]
        out.append((pc.kind, P, s, T, E, np.cross(T, E), k0, k1))
    return out


def _bspline_face(P, s, T, E, F, k0, k1, r, tol):
    cols, d0, d1 = [], [], []
    for cx, cy, _ in _CIRCLE:
        off = r * (cx * E + cy * F)
        cols.append(P + off)
        # ねじれない向きの微分は e' = -(κ·e) t
        d0.append(T[0] * (1 - k0 @ off[0]))
        d1.append(T[-1] * (1 - k1 @ off[-1]))
    spl = make_interp_spline(s, np.stack(cols, 1), 3,
                             bc_type=([(1, np.array(d0))], [(1, np.array(d1))]))
    nu = spl.c.shape[0]
    poles, w = TColgp_Array2OfPnt(1, nu, 1, 9), TColStd_Array2OfReal(1, nu, 1, 9)
    for i in range(nu):
        for j in range(9):
            poles.SetValue(i + 1, j + 1, gp_Pnt(*map(float, spl.c[i, j])))
            w.SetValue(i + 1, j + 1, float(_CIRCLE[j, 2]))
    kn, mu = np.unique(spl.t, return_counts=True)
    surf = Geom_BSplineSurface(poles, w, _reals(kn), _reals([0, .25, .5, .75, 1]),
                               _ints(mu), _ints([3, 2, 2, 2, 3]), 3, 2, False, False)
    return BRepBuilderAPI_MakeFace(surf, tol).Face()


def _reals(v):
    a = TColStd_Array1OfReal(1, len(v))
    for i, x in enumerate(v, 1):
        a.SetValue(i, float(x))
    return a


def _ints(v):
    a = TColStd_Array1OfInteger(1, len(v))
    for i, x in enumerate(v, 1):
        a.SetValue(i, int(x))
    return a


def tube_faces(frame_list, r: float, tol: float) -> list:
    """半径 r の管の側面（区間ごとに 1 面）"""
    out = []
    for kind, P, s, T, E, F, k0, k1 in frame_list:
        if kind == "line":
            ax = gp_Ax3(gp_Pnt(*map(float, P[0])), gp_Dir(*map(float, T[0])), gp_Dir(*map(float, E[0])))
            out.append(BRepBuilderAPI_MakeFace(Geom_CylindricalSurface(ax, r), 0.0, 2 * math.pi,
                                               0.0, float(s[-1]), tol).Face())
        else:
            out.append(_bspline_face(P, s, T, E, F, k0, k1, r, tol))
    return out
