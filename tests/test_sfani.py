import datetime as dt
import json
import shutil

import netCDF4
import numpy as np
import pytest
from PIL import Image

from sfincstools import sfani


def make_model(folder, rotation=0):
    """6 x 4 cells of 10 m, bed at 0 m, one inactive corner; the first t columns are 1 m deep at time step t, 0.1 m elsewhere."""
    folder.mkdir()
    (folder / "sfincs.inp").write_text(
        f"mmax = 6\nnmax = 4\ndx = 10\ndy = 10\nx0 = 1000\ny0 = 2000\nrotation = {rotation}\nepsg = 32651\n")
    zb = np.zeros((4, 6))
    zb[3, 5] = -99999
    with netCDF4.Dataset(str(folder / "sfincs_map.nc"), "w") as ds:
        for name, size in (("n", 4), ("m", 6), ("time", 5)):
            ds.createDimension(name, size)
        t = ds.createVariable("time", "f4", ("time",))
        t.units = "seconds since 2020-01-01 00:00:00"
        t[:] = np.arange(5) * 3600.0
        ds.createVariable("zb", "f4", ("n", "m"), fill_value=-99999.0)[:] = zb
        zs = np.full((5, 4, 6), 0.1)
        for k in range(5):
            zs[k, :, :k] = 1.0
        zs[0] = -99999                                                      # dry
        zs[:, 3, 5] = -99999
        ds.createVariable("zs", "f4", ("time", "n", "m"), fill_value=-99999.0)[:] = zs
    return folder


@pytest.fixture
def model(tmp_path):
    return make_model(tmp_path / "event01")


@pytest.fixture
def aoi(tmp_path):
    """Two zones: columns 0-1 (west) and 4-5 (east)."""
    def zone(name, x0, x1):
        return {"type": "Feature", "properties": {"name": name}, "geometry": {
            "type": "Polygon", "coordinates": [[[x0, 2000], [x1, 2000], [x1, 2040], [x0, 2040], [x0, 2000]]]}}
    f = tmp_path / "aoi.geojson"
    f.write_text(json.dumps({"type": "FeatureCollection", "features": [zone("west", 1000, 1020), zone("east", 1040, 1060)]}))
    return f


def test_read(model, aoi):
    r = sfani.read_flood(model)
    assert r["source"] == "zs - zb" and len(r["times"]) == 5 and r["stats"]["active_cells"] == 23
    assert r["stats"]["flooded_cells"] == 16 and r["window"] == (0, 5, 0, 3)          # largest extent: 4 columns
    r = sfani.read_flood(model, aoi=str(aoi), where="name=west")
    assert r["window"][0] == 0 and r["stats"]["active_cells"] == 8 and r["aoi_mask"].sum() == 8
    hour = dt.datetime(2020, 1, 1, 1)
    r = sfani.read_flood(model, start=hour, end=hour + dt.timedelta(hours=2), every=2)
    assert r["indices"] == [1, 3] and r["stats"]["flooded_cells"] == 12
    with pytest.raises(SystemExit, match="no output between"):
        sfani.read_flood(model, start=dt.datetime(2021, 1, 1))


@pytest.mark.parametrize("rotation", [0, 30])
def test_frames(tmp_path, rotation):
    """The coloured part of the map grows with the flood, and equals a complete redraw of the figure."""
    r = sfani.read_flood(make_model(tmp_path / "m", rotation))
    frames = list(sfani._frames(r, None, False, None, False, 6, 60, False))
    blue = [int(((f[..., 2].astype(int) - f[..., 0]) > 60).sum()) for f in frames]
    one = blue[2] - blue[1]
    assert len(frames) == 5 and blue[1] - blue[0] == pytest.approx(one, rel=0.1) and one > 500
    assert blue[4] - blue[0] == pytest.approx(4 * one, rel=0.1)


def test_aoi_only(model, aoi):
    """Cells outside the area of interest are not coloured: the east zone stays dry."""
    r = sfani.read_flood(model, aoi=str(aoi), where="name=east")
    assert r["stats"]["flooded_cells"] == 0
    frames = list(sfani._frames(r, None, False, None, False, 6, 60, False))
    h = slice(60, 200)                                                      # map part, without the text above it
    assert all((f[h] == frames[0][h]).all() for f in frames)
    lined = next(sfani._frames(r, None, False, None, False, 6, 60, False, outline=True))
    assert (lined[h] != frames[0][h]).any()                                 # the outline is drawn only on request


def test_gif(model, aoi, capsys):
    sfani.main([str(model), "--aoi", str(aoi), "--no-basemap", "--dpi", "50", "--fps", "5"])
    out = model / "event01_flood_aoi.gif"
    with Image.open(out) as im:
        assert im.n_frames == 5 and im.info["duration"] == 200
    capsys.readouterr().out.encode("cp950")                                 # can be redirected on a Chinese Windows
    with pytest.raises(SystemExit):
        sfani.main([str(model), "-o", "x.avi"])


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_mp4(model, tmp_path):
    sfani.main([str(model), "--no-basemap", "--dpi", "51", "-o", str(tmp_path / "a.mp4")])
    assert (tmp_path / "a.mp4").read_bytes()[4:8] == b"ftyp"


def write_bathy(path, x0=1000.0, y1=2040.0, epsg=32651, nx=30, ny=20):
    """2 m pixels: 0 m, but 0.8 m in the northern 6 m of every row of cells and no data in the two western columns of pixels."""
    rasterio = pytest.importorskip("rasterio")
    z = np.zeros((ny, nx), "f4")
    z[np.arange(ny) % 5 < 3] = 0.8                                          # row 0 is the northern one
    z[:, :2] = -999
    with rasterio.open(path, "w", driver="GTiff", width=nx, height=ny, count=1, dtype="float32", nodata=-999, crs=f"EPSG:{epsg}",
                       transform=rasterio.transform.from_origin(x0, y1, 2, 2)) as ds:
        ds.write(z, 1)
    return path


def test_bathy(model, aoi, tmp_path, capsys):
    f = write_bathy(tmp_path / "dem.tif")
    r = sfani.read_flood(model, bathy=f)
    assert r["bathy"]["rx"] == r["bathy"]["ry"] == 5 and r["gi"]["dx"] == 2 and r["aoi_mask"].shape == (20, 28)      # cropped to the data
    last = list(sfani._depths(r["map"], r["source"], r["indices"], r["window"], r["bathy"]))[-1]
    assert last[0, 3] == pytest.approx(1.0) and last[4, 3] == pytest.approx(0.2)       # row 0 is the southern one
    assert last[1, 17] == pytest.approx(1.0) and last[1, 18] == pytest.approx(0.1)     # flooded: the cells of 4 columns
    assert r["stats"]["flooded_area_km2"] * 1e6 == pytest.approx(18 * 8 * 4)            # 18 columns x 8 rows of 2 x 2 m
    assert not r["notes"]
    r = sfani.read_flood(model, aoi=str(aoi), where="name=west", bathy=f)
    assert r["bathy"]["cells"] == (0, 2, 0, 3) and r["stats"]["flooded_area_km2"] * 1e6 == pytest.approx(8 * 8 * 4)
    sfani.main([str(model), "--bathy", str(f), "--no-basemap", "--dpi", "50"])
    assert (model / "event01_flood_subgrid.gif").is_file() and "5 x 5 pixels of 2 m" in capsys.readouterr().out


def test_bathy_rotated(tmp_path):
    """Pixels are sampled at their place on the map: a west-east slope of the raster turns with the grid."""
    rasterio = pytest.importorskip("rasterio")
    f = tmp_path / "slope.tif"
    with rasterio.open(f, "w", driver="GTiff", width=200, height=200, count=1, dtype="float32",
                       transform=rasterio.transform.from_origin(900, 2150, 1, 1)) as ds:
        ds.write(np.tile(np.arange(200, dtype="f4") + 900.5, (200, 1)), 1)
    r = sfani.read_flood(make_model(tmp_path / "m", 30), bathy=f)
    b, gi = r["bathy"], r["bathy"]["gi"]
    for n, m in ((0, 0), (39, 0), (0, 59), (17, 23)):
        assert b["z"][n, m] == pytest.approx(sfani.world(gi, m + 0.5, n + 0.5)[0], abs=0.51)


def test_bathy_differs(model, tmp_path):
    """A raster that is not the bed of the model is reported; other coordinates are refused."""
    rasterio = pytest.importorskip("rasterio")
    f = write_bathy(tmp_path / "dem.tif")
    with rasterio.open(f, "r+") as ds:
        z = ds.read(1)
        z[:, 5:10] = 3.0                                                    # the second column of cells is above the water
        ds.write(z, 1)
    notes = " ".join(sfani.read_flood(model, bathy=f)["notes"])
    assert "4 of 23 cells differs" in notes and "model lower in 4" in notes and "4 cells flooded in the model" in notes
    with pytest.raises(SystemExit, match="EPSG:3826"):
        sfani.read_flood(model, bathy=write_bathy(tmp_path / "tw.tif", epsg=3826))
    with pytest.raises(SystemExit, match="does not overlap"):
        sfani.read_flood(model, bathy=write_bathy(tmp_path / "far.tif", x0=9000.0))
