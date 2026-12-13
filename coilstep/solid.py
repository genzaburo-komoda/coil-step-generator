"""中心線から立体を作り、検査して STEP に書き出す。CAD の計算には OpenCASCADE（OCP）を使う。"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace,
                                BRepBuilderAPI_MakeSolid, BRepBuilderAPI_MakeWire,
                                BRepBuilderAPI_Sewing)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepLib import BRepLib
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GC import GC_MakeArcOfCircle
from OCP.GeomAbs import GeomAbs_BSplineSurface, GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Plane
from OCP.GeomAPI import GeomAPI_Interpolate
from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pln, gp_Pnt, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.Message import Message
from OCP.Quantity import Quantity_Color, Quantity_TOC_sRGB
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TColgp import TColgp_HArray1OfPnt
from OCP.TColStd import TColStd_HArray1OfReal
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SHELL, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound
from OCP.XCAFDoc import XCAFDoc_ColorSurf, XCAFDoc_DocumentTool

from scipy.interpolate import BSpline

from .path import CoilPath, Piece
from .tube import frames, tube_faces

# OCC が標準出力に出す進行状況を止める
for _pr in list(Message.DefaultMessenger_s().Printers()):
    Message.DefaultMessenger_s().RemovePrinter(_pr)


def _pnt(v):
    return gp_Pnt(float(v[0]), float(v[1]), float(v[2]))


def _edge(pc: Piece):
    if pc.kind == "line":
        return BRepBuilderAPI_MakeEdge(_pnt(pc.pts[0]), _pnt(pc.pts[1])).Edge()
    if pc.kind == "arc":
        return BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(*map(_pnt, pc.pts)).Value()).Edge()
    # 曲線の変数を弧の長さとほぼ等しくとる。こうすると端の接線は単位ベクトルをそのまま使える
    # （OCC 任せの接線の自動スケールは、1 周に近い区間で曲線が波打つ原因になる）。
    step = np.linalg.norm(np.diff(pc.pts, axis=0), axis=1)
    par = np.concatenate([[0.0], np.cumsum(step)])
    arr = TColgp_HArray1OfPnt(1, len(pc.pts))
    prm = TColStd_HArray1OfReal(1, len(pc.pts))
    for i, (q, u) in enumerate(zip(pc.pts, par), 1):
        arr.SetValue(i, _pnt(q))
        prm.SetValue(i, float(u))
    it = GeomAPI_Interpolate(arr, prm, False, 1e-9)
    it.Load(gp_Vec(*map(float, pc.t0)), gp_Vec(*map(float, pc.t1)), False)
    it.Perform()
    return BRepBuilderAPI_MakeEdge(it.Curve()).Edge()


def make_edges(path: CoilPath) -> list:
    return [_edge(pc) for pc in path.pieces]


def make_wire(edges):
    mk = BRepBuilderAPI_MakeWire()
    for e in edges:
        mk.Add(e)
        if not mk.IsDone():
            raise RuntimeError("中心線をつなげませんでした")
    return mk.Wire()


def sample(edges, curve_step: float, line_step: float):
    """実際の CAD の曲線から、点と単位接線を取り出す（隙間の検査用）。直線は粗くてよい。"""
    P, T = [], []
    for e in edges:
        c = BRepAdaptor_Curve(e)
        a, b = c.FirstParameter(), c.LastParameter()
        q, v = gp_Pnt(), gp_Vec()
        probe = []
        for u in np.linspace(a, b, 33):
            c.D1(float(u), q, v)
            probe.append((q.X(), q.Y(), q.Z()))
        length = np.linalg.norm(np.diff(probe, axis=0), axis=1).sum()
        step = line_step if c.GetType() == GeomAbs_Line else curve_step
        n = max(4, math.ceil(length / step))
        for k, u in enumerate(np.linspace(a, b, n + 1)):
            if k == 0 and P:
                continue
            c.D1(float(u), q, v)
            P.append((q.X(), q.Y(), q.Z()))
            t = np.array([v.X(), v.Y(), v.Z()])
            T.append(t / np.linalg.norm(t))
    return np.array(P), np.array(T)


def subshapes(shape, kind) -> list:
    ex, out = TopExp_Explorer(shape, kind), []
    while ex.More():
        out.append(ex.Current())
        ex.Next()
    return out


_GAUSS = {k: np.polynomial.legendre.leggauss(k) for k in (3, 4)}   # 点と重みの表


def _gauss_nodes(breaks, k):
    """区間ごとに k 点のガウス求積をするための点と重み"""
    x, w = _GAUSS[k]
    lo, hi = np.asarray(breaks[:-1])[:, None], np.asarray(breaks[1:])[:, None]
    return ((lo + hi) / 2 + (hi - lo) / 2 * x).ravel(), ((hi - lo) / 2 * w).ravel()


def _surface_grid(srf, us, vs):
    """面の上の格子点の位置と、法線ベクトル（長さ＝面積の倍率）。どちらも [u, v, xyz] の配列。"""
    if srf.GetType() != GeomAbs_BSplineSurface:
        p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
        P, N = np.empty((len(us), len(vs), 3)), np.empty((len(us), len(vs), 3))
        for i, u in enumerate(us):
            for j, v in enumerate(vs):
                srf.D1(float(u), float(v), p, du, dv)
                n = du.Crossed(dv)
                P[i, j], N[i, j] = (p.X(), p.Y(), p.Z()), (n.X(), n.Y(), n.Z())
        return P, N
    # 点の数が多いので、制御点を取り出して配列でまとめて計算する
    b = srf.BSpline().Copy()
    if b.IsUPeriodic():                      # STEP から読むと周方向が「周期的」な表し方に変わる
        b.SetUNotPeriodic()
    if b.IsVPeriodic():
        b.SetVNotPeriodic()
    nu, nv = b.NbUPoles(), b.NbVPoles()
    C = np.empty((nu, nv, 4))
    for i in range(nu):
        for j in range(nv):
            q, w = b.Pole(i + 1, j + 1), b.Weight(i + 1, j + 1)
            C[i, j] = q.X() * w, q.Y() * w, q.Z() * w, w
    ku = np.repeat([b.UKnot(i) for i in range(1, b.NbUKnots() + 1)],
                   [b.UMultiplicity(i) for i in range(1, b.NbUKnots() + 1)])
    kv = np.repeat([b.VKnot(i) for i in range(1, b.NbVKnots() + 1)],
                   [b.VMultiplicity(i) for i in range(1, b.NbVKnots() + 1)])
    su = BSpline(ku, C, b.UDegree())
    sv = BSpline(kv, np.eye(nv), b.VDegree())
    Bv, dBv = sv(vs), sv(vs, 1)
    H, Hu = su(us), su(us, 1)
    S = np.einsum("ijk,vj->ivk", H, Bv)
    Su, Sv = np.einsum("ijk,vj->ivk", Hu, Bv), np.einsum("ijk,vj->ivk", H, dBv)
    w = S[..., 3:]
    P = S[..., :3] / w
    du, dv = (Su[..., :3] - P * Su[..., 3:]) / w, (Sv[..., :3] - P * Sv[..., 3:]) / w
    return P, np.cross(du, dv)


def volume(solid) -> float:
    """体積。面ごとに ∮ r·n dA / 3 を積分する（ガウスの発散定理）。
    OCC の既定の体積計算は 1 周ぶんの長い面で 1% 近くずれ、適応積分は正確だが非常に遅いため、
    管の面の性質に合わせた求積を自前で行う。"""
    total = 0.0
    for f in subshapes(solid, TopAbs_FACE):
        face = TopoDS.Face_s(f)
        sign = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
        srf = BRepAdaptor_Surface(face)
        if srf.GetType() == GeomAbs_Plane:
            g = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, g)
            pl = srf.Plane()
            q, n = pl.Location(), pl.Axis().Direction()
            # 左手系の平面では、面の表裏が軸の向きと逆になる
            k = 1.0 if pl.Direct() else -1.0
            total += sign * k * g.Mass() * (q.X() * n.X() + q.Y() * n.Y() + q.Z() * n.Z()) / 3
            continue
        ub = [srf.FirstUParameter(), srf.LastUParameter()]
        vb = [srf.FirstVParameter(), srf.LastVParameter()]
        if srf.GetType() == GeomAbs_Cylinder:
            ub = np.linspace(*ub, 5)
        else:
            b = srf.BSpline()
            kn = [b.UKnot(i) for i in range(1, b.NbUKnots() + 1)]
            ub = [ub[0]] + [k for k in kn if ub[0] + 1e-9 < k < ub[1] - 1e-9] + [ub[1]]
            vb = np.linspace(*vb, 5)
        us, uw = _gauss_nodes(ub, 3 if len(ub) > 5 else 4)
        vs, vw = _gauss_nodes(vb, 4)
        P, n = _surface_grid(srf, us, vs)
        part = float(np.einsum("i,j,ijk,ijk->", uw, vw, P, n))
        total += sign * part / 3
    return total


def _closed_solid(faces, tol):
    """面をとじ合わせて 1 つの立体にする"""
    sew = BRepBuilderAPI_Sewing(tol)
    for f in faces:
        sew.Add(f)
    sew.Perform()
    shells = subshapes(sew.SewedShape(), TopAbs_SHELL)
    if len(shells) != 1 or sew.NbFreeEdges() != 0:
        raise RuntimeError("立体の面が閉じませんでした")
    solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(shells[0])).Solid()
    BRepLib.OrientClosedSolid_s(solid)
    return solid


def _circle(p, t, radius):
    ax = gp_Ax2(_pnt(p), gp_Dir(*map(float, t)))
    return BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(gp_Circ(ax, radius)).Edge()).Wire()


def _end_face(p, t, radius, hole_radius=0.0):
    """端面（円、または皮膜用の輪）"""
    mk = BRepBuilderAPI_MakeFace(gp_Pln(_pnt(p), gp_Dir(*map(float, t))), _circle(p, t, radius))
    if hole_radius > 0:
        mk.Add(TopoDS.Wire_s(_circle(p, t, hole_radius).Reversed()))
    return mk.Face()


def make_bodies(path: CoilPath, wire_d: float, insulation: float) -> dict:
    """導体と（必要なら）皮膜の立体。
    皮膜の内側の面には導体の側面をそのまま使うので、境界面は完全に一致する。"""
    fr = frames(path.pieces)
    # 端面の円の継ぎ目は、側面の継ぎ目と同じ位置にそろえる
    ends = [(f[1][i], f[3][i]) for f, i in ((fr[0], 0), (fr[-1], -1))]
    r, tol = wire_d / 2, 1e-5 * wire_d
    inner = tube_faces(fr, r, tol)
    bodies = {"conductor": _closed_solid(inner + [_end_face(*e, r) for e in ends], tol)}
    if insulation > 0:
        ro = r + insulation
        outer = tube_faces(fr, ro, tol)
        bodies["insulation"] = _closed_solid(
            outer + inner + [_end_face(*e, ro, r) for e in ends], tol)
    return bodies


def is_valid(shape) -> bool:
    return BRepCheck_Analyzer(shape).IsValid()


COLORS = {"conductor": (0.80, 0.45, 0.20), "insulation": (0.85, 0.62, 0.30)}


def step_bytes(bodies: dict, product: str = "coil") -> bytes:
    """1 つの部品の中に、名前と色の付いた立体を並べた STEP（AP214、mm）を作る"""
    comp, bld = TopoDS_Compound(), BRep_Builder()
    bld.MakeCompound(comp)
    for b in bodies.values():
        bld.Add(comp, b)
    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    shapes = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    colors = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    label = shapes.AddShape(comp, False)
    TDataStd_Name.Set_s(label, TCollection_ExtendedString(product))
    for name, b in bodies.items():
        sub = shapes.AddSubShape(label, b)
        TDataStd_Name.Set_s(sub, TCollection_ExtendedString(name))
        colors.SetColor(sub, Quantity_Color(*COLORS[name], Quantity_TOC_sRGB), XCAFDoc_ColorSurf)
    w = STEPCAFControl_Writer()             # 先に作る（設定項目が使えるようになる）
    Interface_Static.SetCVal_s("write.step.schema", "AP214IS")
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    Interface_Static.SetIVal_s("write.stepcaf.subshapes.name", 1)
    # 面の上での 2 次元の曲線（任意の付加情報）は書かない。四角い軸ではこれが容量の大半を占める
    Interface_Static.SetIVal_s("write.surfacecurve.mode", 0)
    w.SetColorMode(True)
    w.SetNameMode(True)
    w.Transfer(doc, STEPControl_AsIs)
    return _write(w)


def wire_step_bytes(wire) -> bytes:
    w = STEPControl_Writer()
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    w.Transfer(wire, STEPControl_AsIs)
    return _write(w)


def _write(writer) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "coil.step"
        if writer.Write(str(f)) != IFSelect_RetDone:
            raise RuntimeError("STEP の書き出しに失敗しました")
        return f.read_bytes()


def read_step(data: bytes):
    """STEP を読み直す（出力の検査用）"""
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "check.step"
        f.write_bytes(data)
        r = STEPControl_Reader()
        if r.ReadFile(str(f)) != IFSelect_RetDone:
            raise RuntimeError("書き出した STEP を読み直せませんでした")
        r.TransferRoots()
        return r.OneShape()


def triangles(shape, n_around: int = 16):
    """画面表示用の三角形。CAD の面の上の点を格子状に取り出す。戻り値は (頂点, 法線, 番号)。
    皮膜の内側の面は導体の表面と重なって見えないので省く。"""
    V, N, I, base = [], [], [], 0
    for f in subshapes(shape, TopAbs_FACE):
        face = TopoDS.Face_s(f)
        flip = face.Orientation() == TopAbs_REVERSED
        srf = BRepAdaptor_Surface(face)
        if srf.GetType() == GeomAbs_Plane:
            v, n, i = _flat_triangles(face)
        else:
            v, n, i = _grid_triangles(srf, n_around)
        if flip:
            n, i = -n, i[:, ::-1]
        if srf.GetType() != GeomAbs_Plane and _faces_inward(srf, v, n, n_around):
            continue
        V.append(v)
        N.append(n)
        I.append(i + base)
        base += len(v)
    return (np.concatenate(V).astype("<f4"), np.concatenate(N).astype("<f4"),
            np.concatenate(I).astype("<u4"))


def _faces_inward(srf, P, N, n_around) -> bool:
    """管の面の法線が、管の中心を向いているか（＝穴の面か）"""
    shape = (n_around + 1, -1, 3) if srf.GetType() == GeomAbs_Cylinder else (-1, n_around + 1, 3)
    axis = 0 if srf.GetType() == GeomAbs_Cylinder else 1
    P, N = P.reshape(shape), N.reshape(shape)
    mid = np.take(P, range(n_around), axis).mean(axis, keepdims=True)
    return float(((P - mid) * N).sum()) < 0


def _grid_triangles(srf, n_around):
    u0, u1 = srf.FirstUParameter(), srf.LastUParameter()
    v0, v1 = srf.FirstVParameter(), srf.LastVParameter()
    if srf.GetType() == GeomAbs_Cylinder:    # 円筒は u が周方向、v が長さ方向
        nu, nv = n_around, 1
    else:                                    # 曲線部は u が長さ方向、v が周方向
        nu, nv = max(6, round(0.9 * srf.NbUKnots())), n_around
    P, N = _surface_grid(srf, np.linspace(u0, u1, nu + 1), np.linspace(v0, v1, nv + 1))
    P, N = P.reshape(-1, 3), N.reshape(-1, 3)
    N = N / np.linalg.norm(N, axis=1)[:, None]
    k = (np.arange(nu)[:, None] * (nv + 1) + np.arange(nv)).ravel()
    a, b, c, d = k, k + nv + 1, k + nv + 2, k + 1
    return P, N, np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


def _flat_triangles(face):
    BRepMesh_IncrementalMesh(face, 0.02, True, 0.3, False)   # 粗さは大きさに対する割合
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    if tri is None:
        raise RuntimeError("表示用の三角形を作れませんでした")
    trsf = loc.Transformation()
    P = [tri.Node(i).Transformed(trsf) for i in range(1, tri.NbNodes() + 1)]
    I = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)]) - 1
    P = np.array([(q.X(), q.Y(), q.Z()) for q in P])
    ax = BRepAdaptor_Surface(face).Plane().Axis().Direction()
    n = np.array([ax.X(), ax.Y(), ax.Z()])
    t = P[I]                                 # 三角形の回る向きを面の法線にそろえる
    wrong = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) @ n < 0
    I[wrong] = I[wrong][:, ::-1]
    return P, np.tile(n, (len(P), 1)), I


def wire_length(wire) -> float:
    g = GProp_GProps()
    BRepGProp.LinearProperties_s(wire, g)
    return g.Mass()
