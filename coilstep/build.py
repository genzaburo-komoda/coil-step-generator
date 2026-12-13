"""入力 → 検査 → 形状 → 検査 → STEP の全体の流れ。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from OCP.TopAbs import TopAbs_SOLID

from . import solid
from .clearance import measure
from .params import CoilInputError, CoilParams, Issue, ceil_to, size_names, validate
from .path import build_path, needs_detour

RHO_CU_20C = 1.7241e-8    # 標準軟銅（IACS 100%）の 20 ℃ の抵抗率 [Ω·m]


class GeometryError(RuntimeError):
    """入力は成り立つのに、できた形が検査に通らなかった（プログラム側の問題）"""


@dataclass
class CoilResult:
    params: CoilParams
    step: bytes
    centerline_step: bytes
    meshes: dict
    info: dict
    checks: list = field(default_factory=list)


def _fit_path(p: CoilParams):
    """中心線を作り、実際の隙間を測る。足りなければ線の間隔をわずかに広げてやり直す。"""
    tol = max(1e-3 * p.wire_gap, 1e-5 * p.outer_wire_d)
    steps = min(p.r_first * math.radians(5), p.spacing / 4), p.spacing / 3
    scale, detour = 1.0, needs_detour(p)
    for _ in range(8):
        path = build_path(p, scale, detour)
        edges = solid.make_edges(path)
        P, T = solid.sample(edges, *steps)
        c = measure(P, T, p.spacing)
        lack = p.spacing - c.center_distance
        if lack <= tol:
            return path, edges, P, T, c
        if p.lead_style == "parallel" and not detour and len(p.turns) > 1:
            detour = True                   # まっすぐ出すとほかの線に近づきすぎるので、下をくぐらせる
            continue
        scale *= 1 + 1.2 * lack / p.spacing
    raise CoilInputError("線どうしの隙間を確保できませんでした", [
        Issue(n, "大きくすると、線の傾きがゆるくなり隙間を確保しやすくなります",
              ceil_to(getattr(p, n) * 1.25), None) for n in size_names(p)])


def build(p: CoilParams) -> CoilResult:
    """成り立たない入力なら CoilInputError、形状の検査に落ちたら GeometryError。"""
    validate(p)
    path, edges, P, T, clear = _fit_path(p)
    D, checks = p.outer_wire_d, []

    def check(label, ok, detail):
        checks.append({"label": label, "detail": detail})
        if not ok:
            raise GeometryError(f"{label}の検査に通りませんでした（{detail}）")

    gap = clear.center_distance - D
    if math.isfinite(gap):
        check("線どうしの重なり", True, f"皮膜表面の最小隙間 {gap:.4f} mm（指定 {p.wire_gap:g} mm）")
    else:
        check("線どうしの重なり", True, "近接する箇所なし")
    check("曲げによる自己交差", clear.min_bend_radius > 0.55 * D,
          f"最小曲げ半径 {clear.min_bend_radius:.4f} mm（線の半径 {D / 2:g} mm）")

    wire = solid.make_wire(edges)
    ins = p.insulation_thickness if p.include_insulation else 0.0
    try:
        bodies = solid.make_bodies(path, p.wire_diameter, ins)
    except Exception as e:
        raise GeometryError(f"立体を作れませんでした（{e}）") from e
    check("立体の整合性", all(map(solid.is_valid, bodies.values())), f"{len(bodies)} 個の閉じた立体")

    # 管の体積は 断面積 × 中心線の長さ に等しい（パップス・ギュルダンの定理）。
    # CAD が計算した体積と比べ、掃引の失敗や裏返りを見つける。
    length = solid.wire_length(wire)
    r, ro = p.wire_diameter / 2, p.wire_diameter / 2 + ins
    theory = {"conductor": math.pi * r * r * length, "insulation": math.pi * (ro * ro - r * r) * length}
    step = solid.step_bytes(bodies)
    back_solids = solid.subshapes(solid.read_step(step), TopAbs_SOLID)
    back = [solid.volume(s) for s in back_solids]
    ok = len(back) == len(bodies)
    err = max((abs(v / theory[n] - 1) for n, v in zip(bodies, back)), default=1.0)
    check("STEP の読み直し", ok and err < 1e-3, f"立体 {len(back)} 個、体積の誤差 {err * 100:.4f} %")

    # 画面には、書き出した STEP を読み直した形を表示する（見えているもの＝ファイルの中身）
    meshes = {n: solid.triangles(b) for n, b in zip(bodies, back_solids)}
    info = {
        "outer_size": path.outer_size,
        "total_turns": sum(p.turns),
        "layer_turns": list(p.turns),
        "winding_height": path.winding_height,
        "wire_length": length,
        "pitch": path.pitch,
        "layer_pitch": path.layer_pitch,
        "min_gap": gap if math.isfinite(gap) else None,
        # 2 本の引き出し線が出ていく向きのなす角（0°：同じ向き、180°：反対向き）
        "lead_angle": math.degrees(math.acos(float(np.clip(-(T[0] @ T[-1]), -1, 1)))),
        "conductor_volume": theory["conductor"],
        "dc_resistance_mohm": RHO_CU_20C * length * 1e-3 / (math.pi * (r * 1e-3) ** 2) * 1e3,
        "terminals": [{"point": np.round(P[i], 6).tolist(), "normal": np.round(k * T[i], 6).tolist()}
                      for i, k in ((0, -1), (-1, 1))],
    }
    return CoilResult(p, step, solid.wire_step_bytes(wire), meshes, info, checks)
