"""形状と入力検査のテスト。python -m pytest で実行する。"""
import math
from dataclasses import replace

import numpy as np
import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.TopAbs import TopAbs_SOLID

from coilstep import solid
from coilstep.build import build
from coilstep.clearance import measure
from coilstep.params import CORE_SHAPES, LEAD_STYLES, CoilInputError, CoilParams, validate
from coilstep.path import build_path

BASE = CoilParams()


def per_layer(*turns, **kw):
    return replace(BASE, turns_mode="per_layer", layer_turns=tuple(map(float, turns)), **kw)


def errors(**kw):
    with pytest.raises(CoilInputError) as e:
        p = replace(BASE, **kw)
        validate(p)
        build_path(p)
    return {i.param: i for i in e.value.issues}


@pytest.mark.parametrize("core", CORE_SHAPES)
@pytest.mark.parametrize("style", LEAD_STYLES)
@pytest.mark.parametrize("turns", [(5.25,), (6, 6), (6, 5, 2), (3, 3, 3, 1.5)])
def test_build_all_styles(core, style, turns):
    """build は重なり・立体の整合性・STEP の読み直しと体積まで検査し、落ちれば例外を出す"""
    p = per_layer(*turns, core_shape=core, lead_style=style)
    r = build(p)
    assert r.info["min_gap"] == pytest.approx(p.wire_gap, rel=0.05)
    assert list(r.meshes) == ["conductor", "insulation"]
    for name in r.meshes:
        assert f"MANIFOLD_SOLID_BREP('{name}'".encode() in r.step


def test_dimensions_match_input():
    """読み直した STEP の形そのものから、内径・巻線部の外径・引き出し線の長さを測る"""
    p = replace(BASE, total_turns=12, layers=2)
    r = build(p)
    v = r.meshes["insulation"][0].astype(float)
    rad = np.hypot(v[:, 0], v[:, 1])
    assert 2 * rad.min() == pytest.approx(p.inner_diameter, abs=2e-3)
    assert 2 * rad.max() == pytest.approx(r.info["outer_size"][0], abs=5e-3)
    assert v[:, 2].min() == pytest.approx(-p.outer_wire_d / 2 - p.lead_length, abs=1e-5)


def turned(pieces):
    """軸のまわりを回った量（何周ぶんか）"""
    w = np.concatenate([q.pts for q in pieces])
    a = np.unwrap(np.arctan2(w[:, 1], w[:, 0]))
    return (a[-1] - a[0]) / (2 * math.pi)


def test_rect_dimensions():
    """四角い軸で、内側の 2 辺と外形が入力どおりか、読み直した STEP の形から測る"""
    p = per_layer(6, 5, 2, core_shape="rect", side_a=3, side_b=5)
    r = build(p)
    v = r.meshes["insulation"][0].astype(float)
    v = v[(v[:, 2] > 0.5) & (v[:, 2] < 2.5)]           # 引き出し線を除いた巻線部
    assert 2 * np.abs(v[:, 0]).max() == pytest.approx(r.info["outer_size"][0], abs=5e-3)
    assert 2 * np.abs(v[:, 1]).max() == pytest.approx(r.info["outer_size"][1], abs=5e-3)
    inside = (np.abs(v[:, 0]) < 1.5 - 5e-3) & (np.abs(v[:, 1]) < 2.5 - 5e-3)
    corner = (np.abs(v[:, 0]) > 1.5 - 0.27) & (np.abs(v[:, 1]) > 2.5 - 0.27)
    assert not (inside & ~corner).any()                # 内側の 3 × 5 には何も入り込まない
    assert r.info["outer_size"] == pytest.approx((3 + 2 * (3 * .54 + 2 * .02), 5 + 2 * (3 * .54 + 2 * .02)), abs=2e-3)


def test_layer_turns():
    """層ごとの巻数：線の中心の半径ごとに、回った量が指定どおりか（乗り移りは前後の層に半分ずつ）"""
    p = per_layer(6, 5, 2)
    path = build_path(p)
    assert turned(path.winding) == pytest.approx(13)
    r = lambda q, k: np.hypot(*q.pts[k][:2])
    for j, n in enumerate(p.turns):
        rj = p.r_first + j * path.layer_pitch
        own = [q for q in path.winding if abs(r(q, 0) - rj) < 1e-6 and abs(r(q, -1) - rj) < 1e-6]
        ends = 1 if j in (0, 2) else 2                 # 乗り移りに接する端の数
        assert turned(own) == pytest.approx(n - ends / 6, abs=0.02)
    z = np.concatenate([q.pts[:, 2] for q in path.winding])
    assert z.min() == pytest.approx(0, abs=1e-9) and z.max() < 6 * path.pitch


@pytest.mark.parametrize("core", CORE_SHAPES)
@pytest.mark.parametrize("last,angle", [(2, 180), (2.5, 0)])
def test_parallel_leads(core, last, angle):
    """まっすぐな引き出し線は水平で、総巻数が整数なら反対向き、0.5 の端数なら同じ向き"""
    r = build(per_layer(6, 5, last, core_shape=core, lead_style="parallel"))
    assert r.info["lead_angle"] == pytest.approx(angle, abs=1e-3)
    assert all(abs(t["normal"][2]) < 1e-6 for t in r.info["terminals"])


def test_resistance():
    """抵抗 = 抵抗率 × 長さ ÷ 断面積（直径 0.5 mm、20 ℃ の銅）"""
    r = build(per_layer(3))
    expected = 1.7241e-8 * r.info["wire_length"] * 1e-3 / (math.pi * 0.25e-3 ** 2) * 1e3
    assert r.info["dc_resistance_mohm"] == pytest.approx(expected)


def test_total_turns_is_exact():
    """中心線が軸のまわりを回った角度＝総巻数（引き出し線の曲げの分を除く）"""
    for n in (12.0, 17.25):
        path = build_path(replace(BASE, total_turns=n))
        assert turned(path.winding) == pytest.approx(n)


def test_overlap_is_detected():
    """わざと線の間隔を詰めた中心線を渡すと、重なりとして測れる（検査が素通りしない）"""
    path = build_path(BASE, scale=0.9)
    P, T = solid.sample(solid.make_edges(path), 0.1, 0.1)
    assert measure(P, T, BASE.spacing).center_distance < BASE.outer_wire_d


def test_conductor_and_insulation_do_not_intersect():
    """CAD の論理演算でも、導体と皮膜の共通部分の体積が 0 であること"""
    r = build(replace(BASE, layers=1, total_turns=2, turns_per_layer=2))
    a, b = solid.subshapes(solid.read_step(r.step), TopAbs_SOLID)
    common = BRepAlgoAPI_Common(a, b)
    assert sum(map(solid.volume, solid.subshapes(common.Shape(), TopAbs_SOLID))) < 1e-6


def test_conductor_only():
    r = build(replace(BASE, include_insulation=False, wire_gap=0))
    assert list(r.meshes) == ["conductor"]
    assert b"insulation" not in r.step


def test_centerline_is_exported():
    r = build(BASE)
    assert solid.wire_length(solid.read_step(r.centerline_step)) == pytest.approx(r.info["wire_length"], rel=1e-4)


@pytest.mark.parametrize("kw,param", [
    (dict(total_turns=25), "total_turns"), (dict(total_turns=25), "turns_per_layer"),
    (dict(total_turns=25), "layers"), (dict(total_turns=10), "total_turns"),
    (dict(total_turns=10), "turns_per_layer"), (dict(total_turns=10), "layers"),
    (dict(inner_diameter=0.3), "inner_diameter"), (dict(inner_diameter=0.3), "wire_diameter"),
    (dict(wire_gap=0), "wire_gap"), (dict(wire_gap=-1), "wire_gap"), (dict(wire_gap=50), "wire_gap"),
    (dict(insulation_thickness=0, wire_gap=0), "wire_gap"),
    (dict(insulation_thickness=-0.1), "insulation_thickness"),
    (dict(lead_length=0), "lead_length"), (dict(lead_length=-0.01, lead_style="parallel"), "lead_length"),
    (dict(lead_length=0, lead_style="same_side"), "lead_length"), (dict(lead_length=1e6), "lead_length"),
    (dict(inner_diameter=1e6), "inner_diameter"),
    (dict(core_shape="rect", side_a=0.3), "side_a"), (dict(core_shape="rect", side_a=0.3), "wire_diameter"),
    (dict(core_shape="rect", side_b=1e6), "side_b"), (dict(core_shape="rect", wire_gap=50), "wire_gap"),
    (dict(turns_mode="per_layer", layer_turns=(5, 6, 2)), "layer_turns.0"),
    (dict(turns_mode="per_layer", layer_turns=(5, 6, 2)), "layer_turns.1"),
    (dict(turns_mode="per_layer", layer_turns=(5, 0, 0.5)), "layer_turns.1"),
    (dict(turns_mode="per_layer", layer_turns=(200, 150)), "layer_turns.0"),
])
def test_suggested_range_really_works(kw, param):
    """エラーで示した範囲の両端の値にすると、本当に成り立つ"""
    issue = errors(**kw)[param]
    assert issue.min is not None or issue.max is not None
    for v in (issue.min, issue.max):
        if v is None:
            continue
        name, _, i = param.partition(".")
        if i:
            v = tuple(v if j == int(i) else n for j, n in enumerate(kw[name]))
        p = replace(BASE, **{**kw, name: v})
        if param == "layers":
            p = replace(p, layers=int(v))
        validate(p)
        build_path(p)


def test_basic_rejections():
    assert "layers" in errors(layers=2.5)
    assert "wire_diameter" in errors(wire_diameter=0)
    assert "lead_length" in errors(lead_length=float("nan"))
    assert "lead_style" in errors(lead_style="up")
    assert "layer_turns" in errors(turns_mode="per_layer", layer_turns=())
    assert "layer_turns.1" in errors(turns_mode="per_layer", layer_turns=(3, float("nan")))
