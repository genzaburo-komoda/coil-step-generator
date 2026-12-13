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
from coilstep.params import LEAD_STYLES, CoilInputError, CoilParams, validate
from coilstep.path import build_path

BASE = CoilParams()


def errors(**kw):
    with pytest.raises(CoilInputError) as e:
        p = replace(BASE, **kw)
        validate(p)
        build_path(p)
    return {i.param: i for i in e.value.issues}


@pytest.mark.parametrize("style", LEAD_STYLES)
@pytest.mark.parametrize("layers,turns", [(1, 5.25), (2, 12), (3, 14.5), (4, 24)])
def test_build_all_styles(style, layers, turns):
    """build は重なり・立体の整合性・STEP の読み直しと体積まで検査し、落ちれば例外を出す"""
    p = replace(BASE, layers=layers, total_turns=turns, lead_style=style)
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
    assert 2 * rad.max() == pytest.approx(r.info["outer_diameter"], abs=5e-3)
    assert v[:, 2].min() == pytest.approx(-p.outer_wire_d / 2 - p.lead_length, abs=1e-5)


def test_total_turns_is_exact():
    """中心線が軸のまわりを回った角度＝総巻数（引き出し線の曲げの分を除く）"""
    for n in (12.0, 17.25):
        path = build_path(replace(BASE, total_turns=n))
        w = np.concatenate([q.pts[1:] for q in path.pieces[2:-2]])
        a = np.unwrap(np.arctan2(w[:, 1], w[:, 0]))
        first = np.arctan2(path.pieces[2].pts[0][1], path.pieces[2].pts[0][0])
        assert (a[-1] - a[0] + (a[0] - first) % (2 * math.pi)) / (2 * math.pi) == pytest.approx(n)


def test_overlap_is_detected():
    """わざと線の間隔を詰めた中心線を渡すと、重なりとして測れる（検査が素通りしない）"""
    path = build_path(BASE, scale=0.9)
    P, T = solid.sample(solid.make_edges(path), 0.1)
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
    (dict(lead_length=0), "lead_length"), (dict(lead_length=-0.01, lead_style="horizontal"), "lead_length"),
    (dict(lead_length=0, lead_style="same_side"), "lead_length"), (dict(lead_length=1e6), "lead_length"),
    (dict(inner_diameter=1e6), "inner_diameter"),
])
def test_suggested_range_really_works(kw, param):
    """エラーで示した範囲の両端の値にすると、本当に成り立つ"""
    issue = errors(**kw)[param]
    assert issue.min is not None or issue.max is not None
    for v in (issue.min, issue.max):
        if v is None:
            continue
        p = replace(BASE, **{**kw, param: v})
        if param == "layers":
            p = replace(p, layers=int(v))
        validate(p)
        build_path(p)


def test_basic_rejections():
    assert "layers" in errors(layers=2.5)
    assert "wire_diameter" in errors(wire_diameter=0)
    assert "lead_length" in errors(lead_length=float("nan"))
    assert "lead_style" in errors(lead_style="up")
