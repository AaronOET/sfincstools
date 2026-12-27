import base64
import gzip
import json

import netCDF4
import numpy as np
import pytest

from sfincstools import sfincsmsh


def unpack(text, dtype):
    return np.frombuffer(gzip.decompress(base64.b64decode(text)), dtype)


@pytest.fixture
def model(tmp_path):
    """Regular 4 x 3 grid (m x n); five cells in the index file, the last one inactive (mask 0)."""
    m = tmp_path / "event01"
    m.mkdir()
    (m / "sfincs.inp").write_text(
        "mmax = 4\nnmax = 3\ndx = 10\ndy = 10\nx0 = 1000\ny0 = 2000\nrotation = 0\nepsg = 3826\ninputformat = bin\n"
        "indexfile = sfincs.ind\nmskfile = sfincs.msk\ndepfile = sfincs.dep\nobsfile = sfincs.obs\nweirfile = sfincs.weir\n")
    np.array([5, 1, 2, 4, 5, 12], "<i4").tofile(m / "sfincs.ind")       # count, then 1-based numbers along n first
    np.array([1, 2, 1, 1, 0], "i1").tofile(m / "sfincs.msk")
    np.array([0.5, 1.5, 2.5, 3.5, 9], "<f4").tofile(m / "sfincs.dep")
    (m / "sfincs.obs").write_text('1005 2005 "gauge A"\n')
    (m / "sfincs.weir").write_text("weir </script>\n2 4\n1000 2000 1 0.6\n1020 2010 1 0.6\n")
    return m


def test_regular(model):
    d = sfincsmsh.read_model(model)
    assert d["name"] == "event01" and d["grid"]["cells"] == 4 and d["grid"]["uv"] == 4
    level, n, m, msk = d["cells"]
    assert n.tolist() == [0, 1, 0, 1] and m.tolist() == [0, 0, 1, 1] and msk.tolist() == [1, 2, 1, 1] and not level.any()
    assert [f["key"] for f in d["fields"]] == ["dep"] and d["fields"][0]["data"].tolist() == [0.5, 1.5, 2.5, 3.5]
    assert [x["key"] for x in d["layers"]] == ["weirfile", "obsfile"]
    assert d["layers"][0]["items"][0]["xy"] == [[1000, 2000], [1020, 2010]]
    assert d["layers"][1]["items"] == [{"name": "gauge A", "xy": [[1005, 2005]]}]


def test_main(model, monkeypatch, capsys):
    monkeypatch.setattr(sfincsmsh.webbrowser, "open", lambda url: pytest.fail("browser opened"))
    monkeypatch.chdir(model.parent)                                     # the only model one folder down
    sfincsmsh.main(["--no-open"])
    assert "4 active cells" in capsys.readouterr().out
    page = (model / "sfincs_mesh.html").read_text(encoding="utf-8")
    assert page.count("</script>") == 2                                 # names cannot end the script
    line = next(s for s in page.splitlines() if s.startswith("const D="))
    data = json.loads(line[len("const D="):-1])
    assert unpack(data["cells"][3], "u1").tolist() == [1, 2, 1, 1]
    assert unpack(data["fields"][0]["data"], "<f4").tolist() == [0.5, 1.5, 2.5, 3.5]


def test_find_inp(model, tmp_path, monkeypatch):
    other = model / "other.inp"
    other.write_text("mmax = 1\n")
    assert sfincsmsh.find_inp(other) == other.resolve() and sfincsmsh.find_inp(model).name == "sfincs.inp"
    with pytest.raises(SystemExit, match="no nmax, dx, dy"):
        sfincsmsh.read_model(other)
    (tmp_path / "event02").mkdir()
    (tmp_path / "event02" / "sfincs.inp").write_text("")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="event01, event02"):
        sfincsmsh.find_inp()
    with pytest.raises(SystemExit, match="Not found"):
        sfincsmsh.find_inp(tmp_path / "none")


def test_bad_mask(model):
    np.zeros(5, "i1").tofile(model / "sfincs.msk")
    with pytest.raises(SystemExit, match="no active cells"):
        sfincsmsh.read_model(model)
    np.ones(3, "i1").tofile(model / "sfincs.msk")
    with pytest.raises(SystemExit, match="do not match"):
        sfincsmsh.read_model(model)


def write_quadtree(folder):
    """One 10 m cell next to four 5 m cells, rotated."""
    folder.mkdir()
    (folder / "sfincs.inp").write_text("qtrfile = sfincs.nc\nepsg = 3826\n")
    v = {"level": [1, 2, 2, 2, 2], "n": [1, 1, 2, 1, 2], "m": [1, 3, 3, 4, 4], "mask": [1, 1, 1, 1, 2],
         "mu1": [2, 4, 5, 0, 0], "mu2": [3, 0, 0, 0, 0], "nu1": [0, 3, 0, 5, 0], "nu2": [0] * 5}
    with netCDF4.Dataset(str(folder / "sfincs.nc"), "w") as d:
        d.createDimension("c", 5)
        for k, a in v.items():
            d.createVariable(k, "i4", ("c",))[:] = np.array(a)
        d.setncatts(dict(x0=1000.0, y0=2000.0, dx=10.0, dy=10.0, rotation=30.0, nmax=1, mmax=2, nr_levels=2))
    return folder


def test_quadtree(tmp_path):
    d = sfincsmsh.read_model(write_quadtree(tmp_path / "qt"))
    assert d["grid"]["levels"] == 2 and d["grid"]["rot"] == 30 and d["grid"]["uv"] == 6
    assert d["cells"][0].tolist() == [0, 1, 1, 1, 1] and d["cells"][2].tolist() == [0, 2, 2, 3, 3]
