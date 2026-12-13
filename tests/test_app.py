"""画面から呼ばれる操作のテスト（ウィンドウは開かない）"""
import pytest

from coilstep.app import Api

SMALL = {"layers": 1, "total_turns": 3, "turns_per_layer": 3}


@pytest.fixture(scope="module")
def api():
    a = Api()
    yield a
    a._stop()


class FakeWindow:
    """「名前を付けて保存」で path を選んだことにする"""

    def __init__(self, path):
        self.path = path

    def create_file_dialog(self, *_args, save_filename, **_kw):
        self.suggested = save_filename
        return self.path and (str(self.path),)


def test_generate_and_save(api, tmp_path):
    r = api.generate(SMALL)
    assert set(r["meshes"]) == {"conductor", "insulation"}
    api._window = FakeWindow(tmp_path / "コイル.step")
    assert api.save("coil") == {"saved": str(tmp_path / "コイル.step")}
    data = (tmp_path / "コイル.step").read_bytes()
    assert data.startswith(b"ISO-10303-21;") and len(data) == r["step_size"]
    assert api._window.suggested == "coil_ID4_W0.5_N3_L1.step"
    api._window = FakeWindow(None)
    assert api.save("centerline") == {}
    api._window = FakeWindow(tmp_path / "no_such_folder" / "a.step")
    assert "error" in api.save("coil")


@pytest.mark.parametrize("call", ["check", "generate"])
def test_impossible_input_returns_ranges(api, call):
    r = getattr(api, call)({**SMALL, "total_turns": 9})
    issue = next(i for i in r["error"]["issues"] if i["param"] == "total_turns")
    assert issue["label"] == "総巻数" and issue["max"] == 3


def test_per_layer_rect(api, tmp_path):
    form = {"core_shape": "rect", "turns_mode": "per_layer", "layer_turns": [3, 2], "lead_style": "parallel"}
    assert api.generate(form)["info"]["total_turns"] == 5
    api._window = FakeWindow(tmp_path / "a.step")
    api.save("coil")
    assert api._window.suggested == "coil_4x6_W0.5_N5_L2.step"
    issue = api.check({**form, "layer_turns": [3, None]})["error"]["issues"][0]
    assert issue["param"] == "layer_turns.1" and issue["label"] == "2層目の巻数"


def test_blank_input(api):
    assert api.check({"wire_diameter": None})["error"]["issues"][0]["param"] == "wire_diameter"


def test_valid_input(api):
    assert api.check(SMALL) == {}


def test_recovers_after_crash(api):
    """計算用のプロセスが落ちても、次の計算はできる"""
    for proc in api._pool._processes.values():
        proc.kill()
    r = api.generate(SMALL)
    assert "error" in r or "meshes" in r
    assert "meshes" in api.generate(SMALL)
