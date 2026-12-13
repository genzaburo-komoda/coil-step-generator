"""入力パラメータの定義と検査。

検査に通らないときは CoilInputError を投げる。中身は Issue の一覧で、
「どの入力を、どの範囲にすればよいか」を必ず含む（他の入力を今の値に固定した場合の範囲）。
長さの単位はすべて mm。
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

LEAD_STYLES = ("axial", "same_side", "horizontal")

# 計算量を抑えるための上限と、入力ミスを見つけるための上下限
MAX_TURNS = 300
MAX_LAYERS = 20
WIRE_D_RANGE = (0.005, 20.0)
MAX_RADIUS_RATIO = 500        # 巻き半径 / 仕上がり線径
MIN_LAST_LAYER_TURNS = 0.5    # 最後の層に最低限必要な巻数
MAX_GAP_RATIO = 1.5           # (仕上がり線径 + 隙間) / 最内層の巻き半径
EPS = 1e-9

LABELS = {
    "inner_diameter": "コイル内径",
    "wire_diameter": "線径（導体径）",
    "total_turns": "総巻数",
    "layers": "層数",
    "turns_per_layer": "1層あたりの巻数",
    "insulation_thickness": "皮膜厚",
    "wire_gap": "ワイヤー間距離",
    "lead_length": "引き出し線長さ",
    "lead_style": "引き出し方向",
}
UNITS = {
    "total_turns": "巻", "turns_per_layer": "巻", "layers": "層", "lead_style": "",
}


@dataclass(frozen=True)
class CoilParams:
    inner_diameter: float = 4.0         # 最内層の皮膜の内側の直径
    wire_diameter: float = 0.5          # 導体の直径（皮膜を含まない）
    total_turns: float = 18.0
    layers: int = 3
    turns_per_layer: float = 6.0
    insulation_thickness: float = 0.02  # 片側の厚さ
    wire_gap: float = 0.02              # 隣り合う線の、皮膜の表面どうしの隙間
    lead_length: float = 3.0            # コイルの外形から先に出る長さ
    lead_style: str = "axial"
    include_insulation: bool = True

    @property
    def outer_wire_d(self) -> float:
        """仕上がり線径（皮膜込み）"""
        return self.wire_diameter + 2 * self.insulation_thickness

    @property
    def spacing(self) -> float:
        """隣り合う線の中心どうしに必要な距離"""
        return self.outer_wire_d + self.wire_gap

    @property
    def r_first(self) -> float:
        """最内層の巻き半径（線の中心まで）"""
        return self.inner_diameter / 2 + self.outer_wire_d / 2

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Issue:
    param: str
    message: str
    min: float | None = None
    max: float | None = None

    def to_dict(self) -> dict:
        return {"param": self.param, "label": LABELS.get(self.param, self.param),
                "unit": UNITS.get(self.param, "mm"), "message": self.message,
                "min": self.min, "max": self.max}


class CoilInputError(ValueError):
    """入力が成り立たない。issues に直し方（範囲）が入る。"""

    def __init__(self, summary: str, issues: list[Issue]):
        super().__init__(summary)
        self.summary = summary
        self.issues = issues

    def to_dict(self) -> dict:
        return {"summary": self.summary, "issues": [i.to_dict() for i in self.issues]}


def ceil_to(x: float, digits: int = 4) -> float:
    """範囲の下限用：表示のための丸めで範囲の外に出ないよう切り上げる"""
    k = 10 ** digits
    return math.ceil(x * k - 1e-6) / k


def floor_to(x: float, digits: int = 4) -> float:
    k = 10 ** digits
    return math.floor(x * k + 1e-6) / k


def min_conductor_gap(p: CoilParams) -> float:
    """導体どうしに最低限空ける距離。0 だと短絡し、極端に狭いと解析のメッシュが切れない。"""
    return max(0.001, 0.002 * p.wire_diameter)


def _check_basic(p: CoilParams) -> list[Issue]:
    """1 つの入力だけで決まる範囲"""
    out = []
    for f in fields(p):
        v = getattr(p, f.name)
        if f.name in ("lead_style", "include_insulation"):
            continue
        if not math.isfinite(v):
            out.append(Issue(f.name, "数値を入力してください"))
    if p.lead_style not in LEAD_STYLES:
        out.append(Issue("lead_style", f"{' / '.join(LEAD_STYLES)} のどれかにしてください"))
    if out:
        return out

    def rng(name, lo, hi, msg):
        if not lo - EPS <= getattr(p, name) <= hi + EPS:
            out.append(Issue(name, msg, lo, hi))

    rng("wire_diameter", *WIRE_D_RANGE, "線径が扱える範囲の外です")
    rng("layers", 1, MAX_LAYERS, "層数が扱える範囲の外です")
    if p.layers != int(p.layers):
        out.append(Issue("layers", "層数は整数にしてください", 1, MAX_LAYERS))
    rng("total_turns", 1, MAX_TURNS, "総巻数が扱える範囲の外です")
    rng("turns_per_layer", 1, MAX_TURNS, "1層あたりの巻数が扱える範囲の外です")
    if p.wire_diameter > 0:
        rng("insulation_thickness", 0, p.wire_diameter,
            "皮膜厚は 0 以上、線径以下にしてください")
    if p.wire_gap < 0:
        lo, hi = gap_range(p)
        out.append(Issue("wire_gap", "負の値では隣の線と重なります", ceil_to(lo),
                         floor_to(hi) if hi > lo else None))
    return out


def gap_range(p: CoilParams) -> tuple[float, float]:
    """ワイヤー間距離として成り立つ範囲（他の入力は今の値のまま）"""
    need = min_conductor_gap(p)
    lo = max(0.0, need - 2 * p.insulation_thickness)
    if p.include_insulation and p.insulation_thickness > 0:
        lo = max(lo, need)                  # 皮膜どうしも離す（触れると立体として分離できない）
    return lo, MAX_GAP_RATIO * p.r_first - p.outer_wire_d


def _check_turns(p: CoilParams) -> list[Issue]:
    """総巻数・層数・1層あたりの巻数のつじつま。
    最後の層以外は満巻き、最後の層は MIN_LAST_LAYER_TURNS 以上・満巻き以下とする。"""
    n, m, total = p.turns_per_layer, p.layers, p.total_turns
    k = MIN_LAST_LAYER_TURNS
    lo, hi = max(1.0, (m - 1) * n + k), m * n
    if lo - EPS <= total <= hi + EPS:
        return []
    out = []
    if total > hi:
        why = f"{m}層 × {n:g}巻 では最大 {hi:g} 巻しか巻けません"
    else:
        why = (f"総巻数 {total:g} 巻では {m} 層目まで届きません"
               f"（{m} 層目に {k:g} 巻以上が必要です）")
    if lo <= MAX_TURNS:
        out.append(Issue("total_turns", why, ceil_to(lo), min(floor_to(hi), MAX_TURNS)))
    # 1層あたりの巻数の範囲
    n_lo = max(1.0, total / m)
    n_hi = (total - k) / (m - 1) if m > 1 else float(MAX_TURNS)
    if ceil_to(n_lo) <= floor_to(n_hi):
        out.append(Issue("turns_per_layer", "または、総巻数と層数はそのままで",
                         ceil_to(n_lo), floor_to(n_hi)))
    # 層数の範囲
    ok = [i for i in range(1, MAX_LAYERS + 1) if (i - 1) * n + k <= total + EPS and total <= i * n + EPS]
    if ok:
        out.append(Issue("layers", "または、総巻数と1層あたりの巻数はそのままで", min(ok), max(ok)))
    return out


def _check_winding(p: CoilParams) -> list[Issue]:
    """線の太さ・隙間・内径の関係"""
    out = []
    D = p.outer_wire_d
    # 内径：線の中心の曲げ半径が仕上がり線径以上（＝自分の太さの棒に巻く）
    if p.inner_diameter < D - EPS:
        out.append(Issue("inner_diameter",
                         f"内径が小さすぎて巻けません（仕上がり線径 {D:g} mm 以上が必要です）",
                         ceil_to(D), floor_to(2 * MAX_RADIUS_RATIO * D - D)))
        d_max = p.inner_diameter - 2 * p.insulation_thickness
        d_min = max(WIRE_D_RANGE[0], p.insulation_thickness,
                    p.inner_diameter / (2 * MAX_RADIUS_RATIO - 1) - 2 * p.insulation_thickness)
        if d_max >= d_min:
            out.append(Issue("wire_diameter", "または、内径はそのままで", ceil_to(d_min), floor_to(d_max)))
    elif p.r_first > MAX_RADIUS_RATIO * D:
        out.append(Issue("inner_diameter", "線の太さに対して内径が大きすぎます",
                         ceil_to(D), floor_to(2 * MAX_RADIUS_RATIO * D - D)))

    # 導体どうしの距離（短絡）と、皮膜どうしの接触
    need = min_conductor_gap(p)
    gap_lo, gap_hi = gap_range(p)
    if p.wire_gap < gap_lo - EPS:
        if 2 * p.insulation_thickness + p.wire_gap < need - EPS:
            msg = "隣り合う導体どうしが接触し、短絡します"
        else:
            msg = ("皮膜どうしが接触し、立体として分離できません"
                   "（皮膜を出力しない設定なら 0 でもかまいません）")
        out.append(Issue("wire_gap", msg, ceil_to(gap_lo), floor_to(max(gap_hi, gap_lo))))
    elif p.wire_gap > gap_hi + EPS and not out:
        out.append(Issue("wire_gap", "内径に対して隙間が大きすぎ、らせんが急になりすぎます",
                         ceil_to(gap_lo), floor_to(gap_hi)))
    return out


def validate(p: CoilParams) -> None:
    """成り立たない入力なら CoilInputError を投げる（引き出し線の長さは形状の計算時に調べる）。"""
    issues = _check_basic(p)
    if issues:
        raise CoilInputError("入力値が範囲の外です", issues)
    issues = _check_turns(p) + _check_winding(p)
    if issues:
        raise CoilInputError("この組み合わせでは巻線が成り立ちません", issues)
