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


def test_weir_faces(model):
    """The faces are those whose link between cell centres is crossed, with the crest at their middle; the highest weir is used."""
    (model / "sfincs.weir").write_text("low\n2 4\n1010 2000 4 0.6\n1010 2020 6 0.6\nhigh\n2 4\n1010 1999 9 0.5\n1010 2009 9 0.5\n"
                                       "far\n2 4\n1300 2000 1 0.6\n1310 2010 1 0.6\n")
    low, high, far = sfincsmsh.read_model(model)["layers"][0]["items"]
    assert low["par"] == [[4, 0.6], [6, 0.6]]
    assert low["faces"] == [[1010, 2010, 1010, 2020, 5.5, 0.6]] and high["faces"] == [[1010, 2000, 1010, 2010, 9, 0.5]]
    assert far["faces"] == [] and far["below"] == 0
    np.array([0.5, 1.5, 2.5, 5.5, 9], "<f4").tofile(model / "sfincs.dep")
    assert sfincsmsh.read_model(model)["layers"][0]["items"][0]["below"] == 1
    with netCDF4.Dataset(str(model / "sfincs_subgrid.nc"), "w") as d:       # faces per cell: right, then above
        d.createDimension("np", 5)
        d.createDimension("npuv", 4)
        for k, dim, v in (("z_zmin", "np", 0), ("z_zmax", "np", 1), ("uv_zmin", "npuv", [0, 0, 5.5, 0])):
            d.createVariable(k, "f8", (dim,))[:] = v
    with open(model / "sfincs.inp", "a") as f:
        f.write("sbgfile = sfincs_subgrid.nc\n")
    low = sfincsmsh.read_model(model)["layers"][0]["items"][0]
    assert low["faces"] == [] and low["below"] == 1                         # the crest must be above the bed of the face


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
    (tmp_path / "qt" / "sfincs.thd").write_text("dam\n2 2\n1008.66 2005 \n1003.66 2013.66\n")     # x = 10, y = 0 .. 10 in the grid
    with open(tmp_path / "qt" / "sfincs.inp", "a") as f:
        f.write("thdfile = sfincs.thd\n")
    faces = np.array(sfincsmsh.read_model(tmp_path / "qt")["layers"][0]["items"][0]["faces"])
    assert faces.shape == (2, 4) and np.allclose(np.hypot(*(faces[:, 2:] - faces[:, :2]).T), 5, atol=0.02)      # sides of the small cells
    assert d["cells"][0].tolist() == [0, 1, 1, 1, 1] and d["cells"][2].tolist() == [0, 2, 2, 3, 3]


def write_raster(path, z, x0, y1, res, **kw):
    rasterio = pytest.importorskip("rasterio")
    with rasterio.open(path, "w", driver="GTiff", width=z.shape[1], height=z.shape[0], count=1, dtype="float32", nodata=-999,
                       transform=rasterio.transform.from_origin(x0, y1, res, res), **kw) as ds:
        ds.write(z.astype("f4"), 1)
    return path


def test_bathy(model, tmp_path, monkeypatch, capsys):
    z = np.arange(100 * 100).reshape(100, 100) * 0.01 - 5                   # 1 m pixels, 980 .. 1080 x 1960 .. 2060
    z[45, 30] = -999
    f = write_raster(tmp_path / "dem.tif", z, 980, 2060, 1, crs="EPSG:3826")
    b = sfincsmsh.read_bathy(f, sfincsmsh.read_model(model)["grid"])
    assert (b["w"], b["h"], b["res"], b["sampled"]) == (42, 32, 1, False)   # the 40 x 30 m grid with a margin of 2%
    assert b["t"] == [1, 0, -1, 0, -1, 31]                                  # relative to x0, y0; row 0 is the northern one
    level = np.where(b["data"] == 65535, np.nan, b["low"] + b["data"] * b["step"])
    assert np.isnan(level[45 - 29, 30 - 19]) and np.nanmax(abs(level - z[29:61, 19:61])) < 0.006
    sfincsmsh.main([str(model), "--bathy", str(f), "--no-open"])
    assert "42 x 32 pixels of 1" in capsys.readouterr().out
    line = next(s for s in (model / "sfincs_mesh.html").read_text(encoding="utf-8").splitlines() if s.startswith("const D="))
    packed = json.loads(line[len("const D="):-1])["bathy"]
    assert (np.cumsum(unpack(packed["data"], "<u2").reshape(32, 42), axis=1) % 65536 == b["data"]).all()
    monkeypatch.setattr(sfincsmsh, "MAX_PIXELS", 400)
    b = sfincsmsh.read_bathy(f, sfincsmsh.read_model(model)["grid"])
    assert b["sampled"] and b["w"] * b["h"] <= 400 and b["t"][0] * b["w"] == pytest.approx(42)
    with pytest.raises(SystemExit, match="EPSG:32651"):
        sfincsmsh.read_bathy(write_raster(tmp_path / "utm.tif", z, 980, 2060, 1, crs="EPSG:32651"), sfincsmsh.read_model(model)["grid"])
    with pytest.raises(SystemExit, match="does not overlap"):
        sfincsmsh.read_bathy(write_raster(tmp_path / "far.tif", z, 9000, 2060, 1), sfincsmsh.read_model(model)["grid"])
