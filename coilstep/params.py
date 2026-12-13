"""入力パラメータの定義と検査。

検査に通らないときは CoilInputError を投げる。中身は Issue の一覧で、
「どの入力を、どの範囲にすればよいか」を必ず含む（他の入力を今の値に固定した場合の範囲）。
長さの単位はすべて mm。
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

LEAD_STYLES = ("axial", "same_side", "parallel")
CORE_SHAPES = ("round", "rect")
TURNS_MODES = ("uniform", "per_layer")

# 計算量を抑えるための上限と、入力ミスを見つけるための上下限
MAX_TURNS = 300
MAX_LAYERS = 20
WIRE_D_RANGE = (0.005, 20.0)
MAX_RADIUS_RATIO = 500        # 巻き半径（四角なら辺の半分）/ 仕上がり線径
MIN_LAST_LAYER_TURNS = 0.5    # 最後の層に最低限必要な巻数
MAX_GAP_RATIO = 1.5           # (仕上がり線径 + 隙間) / 最内層の平均の巻き半径
OPPOSITE_RATIO = 1.1          # 四角い軸で、向かい合う線の距離 / (仕上がり線径 + 隙間) の下限
EPS = 1e-9

LABELS = {
    "core_shape": "軸の形",
    "inner_diameter": "コイル内径",
    "side_a": "辺 a",
    "side_b": "辺 b",
    "wire_diameter": "線径（導体径）",
    "turns_mode": "巻数の指定",
    "total_turns": "総巻数",
    "layers": "層数",
    "turns_per_layer": "1層あたりの巻数",
    "layer_turns": "層ごとの巻数",
    "insulation_thickness": "皮膜厚",
    "wire_gap": "ワイヤー間距離",
    "lead_length": "引き出し線長さ",
    "lead_style": "引き出し方向",
}
UNITS = {"total_turns": "巻", "turns_per_layer": "巻", "layer_turns": "巻", "layers": "層"}
CHOICES = {"core_shape": CORE_SHAPES, "turns_mode": TURNS_MODES, "lead_style": LEAD_STYLES}


@dataclass(frozen=True)
class CoilParams:
    core_shape: str = "round"
    inner_diameter: float = 4.0         # 円：最内層の皮膜の内側の直径
    side_a: float = 4.0                 # 四角：最内層の皮膜の内側の寸法（X 方向）
    side_b: float = 6.0                 # 四角：同（Y 方向）
    wire_diameter: float = 0.5          # 導体の直径（皮膜を含まない）
    turns_mode: str = "uniform"         # uniform：次の 3 つで決める / per_layer：layer_turns で決める
    total_turns: float = 18.0
    layers: int = 3
    turns_per_layer: float = 6.0
    layer_turns: tuple[float, ...] = (6.0, 5.0, 2.0)   # 内側の層から順に
    insulation_thickness: float = 0.02  # 片側の厚さ
    wire_gap: float = 0.02              # 隣り合う線の、皮膜の表面どうしの隙間
    lead_length: float = 3.0            # コイルの外形から先に出る長さ
    lead_style: str = "axial"
    include_insulation: bool = True

    @property
    def turns(self) -> tuple[float, ...]:
        """各層の巻数（内側から順に）"""
        if self.turns_mode == "per_layer":
            return tuple(self.layer_turns)
        n = self.turns_per_layer
        return (n,) * (self.layers - 1) + (self.total_turns - (self.layers - 1) * n,)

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
        """最内層の線の中心の曲げ半径。四角い軸では角の部分の半径で、仕上がり線径に等しくとる
        （軸の角に、仕上がり線径の半分の丸みがあるのと同じ）。"""
        if self.core_shape == "rect":
            return self.outer_wire_d
        return self.inner_diameter / 2 + self.outer_wire_d / 2

    @property
    def straight(self) -> tuple[float, float]:
        """最内層の X 方向・Y 方向の直線部の長さ（円なら 0）"""
        if self.core_shape == "rect":
            return self.side_a - self.outer_wire_d, self.side_b - self.outer_wire_d
        return 0.0, 0.0

    @property
    def first_turn_length(self) -> float:
        """最内層の 1 周の長さ（線の中心）"""
        return 2 * sum(self.straight) + 2 * math.pi * self.r_first

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Issue:
    param: str                  # 層ごとの巻数は layer_turns.0, layer_turns.1, …
    message: str
    min: float | None = None
    max: float | None = None

    def to_dict(self) -> dict:
        name, _, i = self.param.partition(".")
        label = f"{int(i) + 1}層目の巻数" if i else LABELS.get(name, name)
        return {"param": self.param, "label": label, "message": self.message,
                "unit": "" if name in CHOICES else UNITS.get(name, "mm"),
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


def size_names(p: CoilParams) -> list[str]:
    """軸の寸法の入力項目"""
    return ["inner_diameter"] if p.core_shape == "round" else ["side_a", "side_b"]


def min_conductor_gap(p: CoilParams) -> float:
    """導体どうしに最低限空ける距離。0 だと短絡し、極端に狭いと解析のメッシュが切れない。"""
    return max(0.001, 0.002 * p.wire_diameter)


def gap_range(p: CoilParams) -> tuple[float, float]:
    """ワイヤー間距離として成り立つ範囲（他の入力は今の値のまま）"""
    need = min_conductor_gap(p)
    lo = max(0.0, need - 2 * p.insulation_thickness)
    if p.include_insulation and p.insulation_thickness > 0:
        lo = max(lo, need)                  # 皮膜どうしも離す（触れると立体として分離できない）
    D = p.outer_wire_d
    hi = MAX_GAP_RATIO * p.first_turn_length / (2 * math.pi) - D
    if p.core_shape == "rect":
        hi = min(hi, (min(p.side_a, p.side_b) + D) / OPPOSITE_RATIO - D)
    return lo, hi


def _check_basic(p: CoilParams) -> list[Issue]:
    """1 つの入力だけで決まる範囲"""
    out = [Issue(n, f"{' / '.join(c)} のどれかにしてください")
           for n, c in CHOICES.items() if getattr(p, n) not in c]
    if out:
        return out
    uniform = p.turns_mode == "uniform"
    used = size_names(p) + ["wire_diameter", "insulation_thickness", "wire_gap", "lead_length"]
    if uniform:
        used += ["total_turns", "layers", "turns_per_layer"]
    out = [Issue(n, "数値を入力してください") for n in used if not math.isfinite(getattr(p, n))]
    if not uniform:
        out += [Issue(f"layer_turns.{i}", "数値を入力してください")
                for i, n in enumerate(p.layer_turns) if not math.isfinite(n)]
        if not 1 <= len(p.layer_turns) <= MAX_LAYERS:
            out.append(Issue("layer_turns", f"層は 1 〜 {MAX_LAYERS} 層にしてください"))
    if out:
        return out

    def rng(name, lo, hi, msg):
        if not lo - EPS <= getattr(p, name) <= hi + EPS:
            out.append(Issue(name, msg, lo, hi))

    rng("wire_diameter", *WIRE_D_RANGE, "線径が扱える範囲の外です")
    if uniform:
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


def _check_uniform_turns(p: CoilParams) -> list[Issue]:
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


def _check_layer_turns(p: CoilParams) -> list[Issue]:
    """層ごとの巻数。次の層は前の層が終わった所から折り返して重ねるので、
    前の層より多く巻くと、下に支える線がない所へはみ出す。"""
    n = p.layer_turns
    last = len(n) - 1
    floor = [MIN_LAST_LAYER_TURNS if 0 < i == last else 1.0 for i in range(len(n))]

    def allowed(i):
        """i 番目の層だけを変えるとき、成り立つ範囲"""
        lo = max(floor[i], n[i + 1] if i < last else 0.0)
        hi = min(n[i - 1] if i > 0 else math.inf, MAX_TURNS - (sum(n) - n[i]))
        return lo, hi

    found: dict[int, str] = {}
    for i, v in enumerate(n):
        if v < floor[i] - EPS:
            found[i] = f"{floor[i]:g} 巻以上が必要です"
    for i in range(1, len(n)):
        if n[i] > n[i - 1] + EPS:
            found.setdefault(i, f"内側の{i}層目（{n[i - 1]:g} 巻）より多いと、下に支える線がなく巻けません")
            found.setdefault(i - 1, f"または、{i + 1}層目はそのままで")
    if not found and sum(n) > MAX_TURNS + EPS:
        i = max(range(len(n)), key=lambda j: n[j])
        found[i] = f"合計が上限の {MAX_TURNS} 巻を超えています"
    out = []
    for i, msg in found.items():
        lo, hi = allowed(i)
        if ceil_to(lo) <= floor_to(hi):
            out.append(Issue(f"layer_turns.{i}", msg, ceil_to(lo), floor_to(hi)))
        elif not msg.startswith("または"):  # この層だけを直しても成り立たない
            out.append(Issue(f"layer_turns.{i}", msg))
    return out


def _check_winding(p: CoilParams) -> list[Issue]:
    """線の太さ・隙間・内側の寸法の関係"""
    out = []
    D, names = p.outer_wire_d, size_names(p)
    size_max = (2 * MAX_RADIUS_RATIO - 1) * D
    # 線の中心の曲げ半径が仕上がり線径以上（＝自分の太さの棒に巻く）になる寸法が必要
    for name in names:
        v = getattr(p, name)
        if v < D - EPS:
            out.append(Issue(name, f"小さすぎて巻けません（仕上がり線径 {D:g} mm 以上が必要です）",
                             ceil_to(D), floor_to(size_max)))
        elif v > size_max + EPS:
            out.append(Issue(name, "線の太さに対して大きすぎます", ceil_to(D), floor_to(size_max)))
    sizes = [getattr(p, n) for n in names]
    if min(sizes) < D - EPS:
        t = p.insulation_thickness
        d_max = min(sizes) - 2 * t
        d_min = max(WIRE_D_RANGE[0], t, max(sizes) / (2 * MAX_RADIUS_RATIO - 1) - 2 * t)
        if d_max >= d_min:
            out.append(Issue("wire_diameter", "または、内側の寸法はそのままで", ceil_to(d_min), floor_to(d_max)))

    # 導体どうしの距離（短絡）と、皮膜どうしの接触
    lo, hi = gap_range(p)
    if p.wire_gap < lo - EPS:
        if 2 * p.insulation_thickness + p.wire_gap < min_conductor_gap(p) - EPS:
            msg = "隣り合う導体どうしが接触し、短絡します"
        else:
            msg = ("皮膜どうしが接触し、立体として分離できません"
                   "（皮膜を出力しない設定なら 0 でもかまいません）")
        out.append(Issue("wire_gap", msg, ceil_to(lo), floor_to(max(hi, lo))))
    elif p.wire_gap > hi + EPS and not out:
        out.append(Issue("wire_gap", "コイルの内側の寸法に対して隙間が大きすぎます", ceil_to(lo), floor_to(hi)))
    return out


def validate(p: CoilParams) -> None:
    """成り立たない入力なら CoilInputError を投げる（引き出し線の長さは形状の計算時に調べる）。"""
    issues = _check_basic(p)
    if issues:
        raise CoilInputError("入力値が範囲の外です", issues)
    turns = _check_layer_turns if p.turns_mode == "per_layer" else _check_uniform_turns
    issues = turns(p) + _check_winding(p)
    if issues:
        raise CoilInputError("この組み合わせでは巻線が成り立ちません", issues)
