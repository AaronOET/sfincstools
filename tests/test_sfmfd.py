import json

import netCDF4
import pytest


@pytest.fixture
def sf_model(tmp_path):
    """Small SFINCS model: 6 x 4 cells of 10 m, bed level = column number, one inactive corner."""
    m = tmp_path / "event01"
    m.mkdir()
    (m / "sfincs.inp").write_text(
        "mmax = 6\nnmax = 4\ndx = 10.0\ndy = 10.0\nx0 = 1000.0\ny0 = 2000.0\nrotation = 0\nepsg = 32651\n"
        "tstart = 20200101 000000\ntstop = 20200101 060000\nobsfile = sfincs.obs\n")
    (m / "sfincs.obs").write_text('1015.0 2015.0 "gauge A"\n1045.0 2025.0 "gauge B"\n')
    zb = [[-99999.0 if (n, k) == (3, 5) else float(k) for k in range(6)] for n in range(4)]
    zsmax = [[max(z, 2.0) if z > -999 else z for z in r] for r in zb]
    with netCDF4.Dataset(str(m / "sfincs_map.nc"), "w") as ds:
        for name, size in (("n", 4), ("m", 6), ("timemax", 1), ("time", 2)):
            ds.createDimension(name, size)
        t = ds.createVariable("time", "f4", ("time",))
        t.units = "seconds since 2020-01-01 00:00:00"
        t[:] = [0.0, 3600.0]
        ds.createVariable("zb", "f4", ("n", "m"), fill_value=-99999.0)[:] = zb
        ds.createVariable("zsmax", "f4", ("timemax", "n", "m"), fill_value=-99999.0)[:] = [zsmax]
    return m


def test_sfmfd(sf_model, tmp_path, capsys):
    import struct
    from sfincstools import sfmfd
    res = sfmfd.extract(str(sf_model))
    s = res["stats"]
    assert res["source"] == "zsmax - zb" and res["gi"]["dx"] == 10
    assert s["active_cells"] == 23 and s["flooded_cells"] == 8 and s["max_depth"] == 2
    assert s["flooded_area_km2"] == pytest.approx(0.0008) and s["volume_m3"] == pytest.approx((4 * 2 + 4 * 1) * 100)
    assert s["class_area_km2"][:2] == [0, 0] and sum(s["class_area_km2"]) == pytest.approx(0.0008)
    svg = sfmfd.plot(res, tmp_path / "d.svg", basemap=False).read_text(encoding="utf-8")
    assert "data:image/png;base64," in svg and ">km<" not in svg and ">m<" in svg        # scale bar in metres
    # region of interest: a GeoJSON polygon over the first column of cells
    roi = tmp_path / "roi.geojson"
    roi.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": "left", "zone": 1},
         "geometry": {"type": "Polygon", "coordinates": [[[1000, 2000], [1012, 2000], [1012, 2040], [1000, 2040], [1000, 2000]]]}},
        {"type": "Feature", "properties": {"name": "right", "zone": 2},
         "geometry": {"type": "Polygon", "coordinates": [[[1041, 2000], [1060, 2000], [1060, 2040], [1041, 2040], [1041, 2000]]]}}]}))
    r = sfmfd.extract(str(sf_model / "sfincs_map.nc"), roi=str(roi), where="zone=1")
    assert [f["name"] for f in r["features"]] == ["left"] and r["clip"]
    assert r["stats"]["active_cells"] == 4 and r["stats"]["flooded_cells"] == 4 and r["stats"]["mean_depth"] == 2
    assert r["window"] == (0, 1, 0, 3)                                      # cropped to the ROI
    r2 = sfmfd.extract(str(sf_model), roi=str(roi))
    assert [f["stats"]["flooded_cells"] for f in r2["features"]] == [4, 0]
    sfmfd.write_csv(r2, tmp_path / "s.csv")
    lines = (tmp_path / "s.csv").read_text(encoding="utf-8").splitlines()
    assert lines[1].startswith("left,4,") and lines[3].startswith("all ROI features,")
    tif = sfmfd.write_raster(r, tmp_path / "d.tif").read_bytes()
    assert tif[:4] == b"II*\x00"
    asc = sfmfd.write_raster(r, tmp_path / "d.asc").read_text().splitlines()
    assert asc[:4] == ["ncols 2", "nrows 4", "xllcorner 1000.0", "yllcorner 2000.0"] and asc[6].split() == ["2.0000", "-9999"]
    with pytest.raises(SystemExit, match="no ROI feature"):
        sfmfd.extract(str(sf_model), roi=str(roi), where="zone=9")
    far = tmp_path / "far.geojson"
    far.write_text(json.dumps({"type": "Polygon", "coordinates": [[[5e5, 5e5], [5e5 + 9, 5e5], [5e5, 5e5 + 9], [5e5, 5e5]]]}))
    with pytest.raises(SystemExit, match="does not overlap"):
        sfmfd.extract(str(sf_model), roi=str(far), roi_crs="EPSG:32651")
    sfmfd.main([str(sf_model), "--aoi", str(roi), "-o", str(tmp_path / "cli.svg"), "--csv", str(tmp_path / "c.csv"), "--obs", "--no-basemap"])
    out = capsys.readouterr().out
    assert "left" in out and "right" in out and (tmp_path / "cli.svg").is_file()
    tags = {}                                                               # GeoTIFF georeferencing tags
    n = struct.unpack("<H", tif[8:10])[0]
    for k in range(n):
        tag, typ, cnt, val = struct.unpack("<HHII", tif[10 + 12 * k:22 + 12 * k])
        tags[tag] = (typ, cnt, val)
    assert {256, 257, 33550, 33922, 34735, 42113} <= set(tags) and tags[256][2] == 2 and tags[257][2] == 4


def test_sfmfd_bathy(sf_model, tmp_path, capsys):
    """2 m pixels at 0.5 m, but at 5 m (dry) in the southern row of pixels of every cell; water level 2 m in columns 0 - 2."""
    rasterio = pytest.importorskip("rasterio")
    import numpy as np
    from sfincstools import sfmfd
    z = np.full((20, 30), 0.5, "f4")
    z[4::5] = 5.0
    dem = tmp_path / "dem.tif"
    with rasterio.open(dem, "w", driver="GTiff", width=30, height=20, count=1, dtype="float32", crs="EPSG:32651",
                       transform=rasterio.transform.from_origin(1000, 2040, 2, 2)) as ds:
        ds.write(z, 1)
    roi = tmp_path / "roi.geojson"
    roi.write_text(json.dumps({"type": "Polygon", "coordinates": [[[1000, 2000], [1010, 2000], [1010, 2040], [1000, 2040], [1000, 2000]]]}))
    r = sfmfd.extract(str(sf_model), roi=str(roi), bathy=dem)
    s = r["stats"]
    assert r["gi"]["dx"] == 2 and r["source"] == "zsmax - dem.tif" and s["active_cells"] == 5 * 20
    assert s["flooded_cells"] == 5 * 16 and s["max_depth"] == pytest.approx(1.5) and s["volume_m3"] == pytest.approx(80 * 1.5 * 4)
    whole = sfmfd.extract(str(sf_model), roi=str(roi), clip=False, bathy=dem)
    assert whole["gi"]["mmax"] == 30 and whole["stats"]["flooded_cells"] == 80
    assert sfmfd.extract(str(sf_model), bathy=dem)["stats"]["active_cells"] == 23 * 25       # not in the inactive corner
    assert any("not the bed of the model" in n for n in r["notes"])
    tif = tmp_path / "depth.tif"
    sfmfd.main([str(sf_model), "--bathy", str(dem), "--aoi", str(roi), "--no-basemap", "--dpi", "50", "--raster", str(tif)])
    assert (sf_model / "event01_maxdepth_subgrid_roi.png").is_file() and "pixels of 2 x 2" in capsys.readouterr().out
    with rasterio.open(tif) as ds:
        assert ds.res == (2, 2) and ds.bounds[:2] == (1000, 2000) and ds.read(1)[0, 0] == pytest.approx(1.5)


def test_sfmfd_png(sf_model, tmp_path):
    pytest.importorskip("matplotlib")
    from sfincstools import sfmfd
    out = sfmfd.plot(sfmfd.extract(str(sf_model)), tmp_path / "d.png", dpi=60, basemap=False)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_sfmfd_transparent_and_frame(sf_model, tmp_path):
    from sfincstools import sfmfd
    res = sfmfd.extract(str(sf_model))
    assert sfmfd._shown_edges(res, 0.3) == [0.3, 0.5, 1.0, 2.0, 3.0]
    assert sfmfd._shown_edges(res, 0.0)[0] == 0.05                         # never below --min-depth
    svg = sfmfd.plot(res, tmp_path / "a.svg", basemap=False).read_text(encoding="utf-8")
    assert "&lt; 0.3 (transparent)" in svg and sfmfd.DRY not in svg
    roi = tmp_path / "roi.geojson"
    roi.write_text(json.dumps({"type": "Polygon", "coordinates": [[[1003, 2004], [1031, 2004], [1031, 2037], [1003, 2004]]]}))
    r = sfmfd.extract(str(sf_model), roi=str(roi))
    assert sfmfd._view(r) == (1003, 1031, 2004, 2037)                      # frame right around the ROI
    whole = sfmfd.extract(str(sf_model), roi=str(roi), clip=False)
    for res, outline, n in ((r, False, 0), (r, True, 1), (whole, False, 1)):    # outline only on request, or when not clipped
        svg = sfmfd.plot(res, tmp_path / "o.svg", basemap=False, outline=outline).read_text(encoding="utf-8")
        assert svg.count("<polygon") == n and svg.count(">ROI<") == n
        ax = sfmfd._draw(res, ("t", "", "", "", "d"), basemap=False, outline=outline)[1]
        assert len(ax.lines) == n


def test_sfmfd_basemap(sf_model, tmp_path, monkeypatch, capsys):
    cx = pytest.importorskip("contextily")
    import numpy as np
    from sfincstools import sfmfd
    res = sfmfd.extract(str(sf_model))
    monkeypatch.setattr(sfmfd, "OSM_CACHE", tmp_path / "tiles")
    monkeypatch.setattr(cx, "bounds2img", lambda w, s, e, n, **k: (np.full((8, 8, 4), 200, "uint8"), (w, e, s, n)))
    svg = sfmfd.plot(res, tmp_path / "b.svg").read_text(encoding="utf-8")
    assert svg.count("<image") == 2 and "OpenStreetMap contributors" in svg

    tile = np.random.default_rng(0).integers(0, 255, (256, 256, 4), "uint8")
    assert sfmfd._blocked(np.tile(tile, (2, 3, 1))) and not sfmfd._blocked(tile)
    assert not sfmfd._blocked(np.full((512, 512, 4), 200, "uint8"))          # plain sea is a real map

    def offline(*a, **k):
        raise ConnectionError("offline")
    monkeypatch.setattr(cx, "bounds2img", offline)
    svg = sfmfd.plot(res, tmp_path / "c.svg").read_text(encoding="utf-8")
    assert svg.count("<image") == 1 and "OpenStreetMap" not in svg and "offline" in capsys.readouterr().err


def test_sfmfd_rasterize_rotated():
    from sfincstools.sfmfd import local, rasterize, world
    gi = {"mmax": 10, "nmax": 6, "dx": 2.0, "dy": 2.0, "x0": 100.0, "y0": 50.0, "rotation": 30.0}
    assert local(gi, *world(gi, 3.0, 5.0)) == pytest.approx((3.0, 5.0))
    ring = [world(gi, a, b) for a, b in ((2, 2), (8, 2), (8, 6), (2, 6), (2, 2))]      # cells m 1-3, n 1-2 in grid coordinates
    hole = [world(gi, a, b) for a, b in ((4, 2.5), (6, 2.5), (6, 3.5), (4, 3.5))]       # cuts out m 2, n 1
    mask = rasterize([ring], gi)
    assert sorted(i for i, v in enumerate(mask) if v) == [n * 10 + m for n in (1, 2) for m in (1, 2, 3)]
    assert sum(rasterize([ring, hole], gi)) == 5
