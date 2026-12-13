"""ウィンドウを開き、画面（static/）からの呼び出しを受けて形状を計算・保存する。

重い CAD の計算は別プロセスで行う。計算側が異常終了しても画面は止まらない。
"""
from __future__ import annotations

import base64
import math
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from concurrent.futures.process import BrokenProcessPool
from dataclasses import fields
from pathlib import Path

from .params import CHOICES, CoilInputError, CoilParams, validate
from .path import build_path

TITLE = "巻線コイル STEP ジェネレーター"
TIMEOUT = 300.0     # 1 回の計算の上限 [秒]


def parse(form: dict) -> CoilParams:
    """画面の入力を CoilParams にする。空欄や文字は NaN にし、validate に「数値を入力してください」と言わせる。"""
    def number(v):
        ok = isinstance(v, (int, float)) and not isinstance(v, bool)
        return float(v) if ok else math.nan

    values = {}
    for f in fields(CoilParams):
        v = form.get(f.name, f.default)
        if f.name in CHOICES:
            v = str(v)
        elif f.name == "include_insulation":
            v = bool(v)
        elif f.name == "layer_turns":
            v = tuple(map(number, v)) if isinstance(v, (list, tuple)) else ()
        else:
            v = number(v)
            if f.name == "layers" and v.is_integer():
                v = int(v)
        values[f.name] = v
    return CoilParams(**values)


def file_name(p: CoilParams, what: str) -> str:
    size = f"ID{p.inner_diameter:g}" if p.core_shape == "round" else f"{p.side_a:g}x{p.side_b:g}"
    return f"{what}_{size}_W{p.wire_diameter:g}_N{sum(p.turns):g}_L{len(p.turns)}.step"


def _job(params: CoilParams) -> dict:
    """別プロセスで動く部分。結果は受け渡しできる形（辞書）にして返す。"""
    from .build import GeometryError, build
    try:
        r = build(params)
    except CoilInputError as e:
        return {"error": e.to_dict()}
    except GeometryError as e:
        return {"error": _failure(str(e))}
    b64 = lambda a: base64.b64encode(a.tobytes()).decode()
    return {
        "files": {"coil": r.step, "centerline": r.centerline_step},
        "view": {"info": r.info, "checks": r.checks, "step_size": len(r.step),
                 "meshes": {n: {"position": b64(v), "normal": b64(nn), "index": b64(i)}
                            for n, (v, nn, i) in r.meshes.items()}},
    }


def _warm_up():
    """CAD のライブラリは読み込みに数秒かかるので、起動時に済ませておく"""
    from . import build  # noqa: F401


def _failure(message: str) -> dict:
    return {"summary": message, "issues": []}


class Api:
    """画面の JavaScript から呼べる操作（名前が _ で始まるものは呼べない）"""

    def __init__(self):
        self._window = None
        self._pool: ProcessPoolExecutor | None = None
        self._lock = threading.Lock()
        self._model: tuple[CoilParams, dict] | None = None   # 最後に作ったモデル
        self._start()

    def _start(self):
        if self._pool is None:
            self._pool = ProcessPoolExecutor(1)
            self._pool.submit(_warm_up)

    def _stop(self):
        if self._pool:
            for proc in list((self._pool._processes or {}).values()):
                proc.kill()
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def check(self, form: dict) -> dict:
        """形を作らずに、入力が成り立つかだけを調べる（入力中の即時表示用）"""
        try:
            p = parse(form)
            validate(p)
            build_path(p)
        except CoilInputError as e:
            return {"error": e.to_dict()}
        return {}

    def generate(self, form: dict) -> dict:
        """モデルを作り、表示用のデータを返す。STEP は保存に備えて手元に持っておく。"""
        bad = self.check(form)
        if bad:
            return bad
        p = parse(form)
        with self._lock:
            self._start()
            try:
                r = self._pool.submit(_job, p).result(TIMEOUT)
            except FutureTimeout:
                self._stop()
                return {"error": _failure(f"計算が {TIMEOUT:g} 秒で終わらなかったため中止しました。"
                                          "巻数を減らすか、皮膜の出力を外してください")}
            except BrokenProcessPool:
                self._stop()
                return {"error": _failure("形状の計算が異常終了しました。寸法を少し変えて試してください")}
            if "error" in r:
                return r
            self._model = (p, r["files"])
            return r["view"]

    def save(self, what: str) -> dict:
        """「名前を付けて保存」を開き、STEP を書き出す。what は coil か centerline。"""
        import webview
        if self._model is None:
            return {"error": "先にモデルを作ってください"}
        p, files = self._model
        chosen = self._window.create_file_dialog(
            webview.FileDialog.SAVE, save_filename=file_name(p, what),
            file_types=("STEP (*.step;*.stp)",))
        if not chosen:
            return {}                        # 取り消し
        path = Path(chosen if isinstance(chosen, str) else chosen[0])
        try:
            path.write_bytes(files[what])
        except OSError as e:
            return {"error": f"保存できませんでした（{e.strerror}）"}
        return {"saved": str(path)}


def main():
    import webview
    api = Api()
    api._window = webview.create_window(
        TITLE, str(Path(__file__).parent / "static" / "index.html"), js_api=api,
        width=1280, height=860, min_size=(420, 500))
    try:
        # 画面の部品はファイルのままでは読み込めないため、この PC の中だけで受け渡しする
        webview.start(http_server=True)
    finally:
        api._stop()
