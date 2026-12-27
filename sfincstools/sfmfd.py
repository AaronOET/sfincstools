"""
sfincstools.sfmfd - Maximum flood depth of a SFINCS run: figure, raster and statistics.

The maximum depth of every cell is taken from sfincs_map.nc: ``hmax`` when SFINCS wrote
it, otherwise the maximum water level minus the bed level (``zsmax - zb``, the largest of
all ``timemax`` frames). For subgrid models ``zb`` is the lowest subgrid level of a cell,
so the depth is the depth at the lowest point of the cell.

With ``--bathy`` the depth is ``zsmax`` minus a bathymetry raster, for every raster pixel (the
subgrid resolution); the figure, the statistics and the raster are then those of the pixels.
Give the raster the subgrid tables were made from; notes tell where it differs from ``zb``.

The figure shows the depth in classes (or a continuous scale) on an OpenStreetMap basemap,
with a scale bar, a north arrow, a colour legend and the flooded area. Depths below 0.3 m
(``--transparent-below``) are left transparent; the statistics and the raster still use
every cell from ``--min-depth`` up. The basemap needs contextily, an internet connection
and the EPSG code of the model; without them the figure is drawn on white.
With ``--aoi`` a region of interest (polygons in a shapefile or GeoJSON file) is
extracted: cells outside it are left out, the map frame with the coordinate tick marks is
fitted tightly around it (``--outline`` also draws its outline); the statistics are given for every ROI feature. ``--no-clip`` draws the ROI on the
whole domain instead.

The depth can also be written as a GeoTIFF (.tif) or ESRI ASCII grid (.asc) raster and
the statistics as CSV.

PNG / PDF / JPG figures are drawn with matplotlib, SVG figures without it. A ROI in another
coordinate system than the model is reprojected with pyproj when it is installed.

Usage
-----
    sfmfd  model                               # model folder (or its sfincs_map.nc)
    sfmfd  model -o maxdepth.png
    sfmfd  model --aoi area.shp                # extract and show only the region of interest
    sfmfd  model --aoi areas.geojson --aoi-where name=Downtown
    sfmfd  model --aoi area.shp --no-clip      # whole domain, ROI outline drawn
    sfmfd  model --classes 0.1,0.5,1,2 --min-depth 0.1
    sfmfd  model --continuous --vmax 3
    sfmfd  model --transparent-below 0.1       # show depths from 0.1 m up
    sfmfd  model --no-basemap --domain         # offline: grey model domain, no OpenStreetMap
    sfmfd  model --aoi area.shp --raster depth.tif --csv stats.csv
    sfmfd  model --bathy dem_5m.tif --aoi area.shp      # depth on the pixels of the bathymetry
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
import struct
import sys
import zlib
from collections import defaultdict
from pathlib import Path

from ._sfmfd_io import (SEQ, SERIES, NcFile, g, nc_times, parse_inp, parse_time, png_base64, read_shp, read_text,
                        read_xy, shp_kind)

DEFAULT_CLASSES = [0.05, 0.3, 0.5, 1.0, 2.0, 3.0]
TRANSPARENT_BELOW = 0.3
NODATA = -9999.0
DRY = "#e9ebef"
ROI_COLOUR = "#1d2433"
RAMP = SEQ[4:]
# OpenStreetMap's tile policy asks for a stable client name (library defaults are blocked) and a tile cache kept on disk
OSM_USER_AGENT = "flood-depth-map/1.0"
OSM_CACHE = Path.home() / ".cache" / "sfmfd_tiles"
OSM_CREDIT = "© OpenStreetMap contributors"


# --------------------------------------------------------------------------- #
# Model and depth
# --------------------------------------------------------------------------- #
def find_map(arg: str) -> tuple[Path, Path | None]:
    p = Path(arg).expanduser().resolve()
    if not p.exists():
        sys.exit(f"Path not found: {p}")
    if p.is_file() and p.suffix.lower() == ".nc":
        mp = p
    else:
        folder = p if p.is_dir() else p.parent
        mp = folder / "sfincs_map.nc"
        if not mp.is_file():
            found = sorted(folder.glob("**/sfincs_map.nc"))
            if len(found) != 1:
                sys.exit(f"No sfincs_map.nc in {folder}" if not found else
                         f"{len(found)} sfincs_map.nc files below {folder}; give the model folder or the file")
            mp = found[0]
    inp = mp.parent / "sfincs.inp"
    return mp, inp if inp.is_file() else None


def _grid_from_nc(nc, inp_params: dict) -> dict:
    nmax, mmax = nc.dim("n"), nc.dim("m")
    if not nmax or not mmax:
        sys.exit("sfincs_map.nc has no regular n x m grid (quadtree models are not supported)")
    gi = {"mmax": mmax, "nmax": nmax}
    if "corner_x" in nc.vars and "corner_y" in nc.vars and nc.shape("corner_x") == [nmax + 1, mmax + 1]:
        cx, cy = nc.read("corner_x"), nc.read("corner_y")
        w = mmax + 1
        x0, y0 = cx[0], cy[0]
        ax, ay = cx[1] - x0, cy[1] - y0              # along m
        bx, by = cx[w] - x0, cy[w] - y0              # along n
        gi.update(x0=x0, y0=y0, dx=math.hypot(ax, ay), dy=math.hypot(bx, by), rotation=math.degrees(math.atan2(ay, ax)))
    else:
        def f(k, d=None):
            try:
                return float(str(inp_params.get(k, d)).split()[0])
            except (TypeError, ValueError, IndexError):
                return d
        gi.update(x0=f("x0", 0.0), y0=f("y0", 0.0), dx=f("dx"), dy=f("dy", f("dx")), rotation=f("rotation", 0.0))
        if not gi["dx"]:
            sys.exit("cannot work out the grid: no corner_x / corner_y in sfincs_map.nc and no sfincs.inp")
    if abs(gi["rotation"]) < 1e-6:
        gi["rotation"] = 0.0
    epsg = None
    if "crs" in nc.vars:
        a = nc.vars["crs"].get("attrs", {})
        for k in ("epsg", "epsg_code"):
            m = re.search(r"(\d{4,6})", str(a.get(k, "")))
            if m:
                epsg = int(m.group(1))
                break
    if epsg is None and inp_params.get("epsg"):
        try:
            epsg = int(float(inp_params["epsg"]))
        except ValueError:
            pass
    gi["epsg"] = epsg
    gi["geographic"] = str(inp_params.get("crsgeo", "0")).strip() == "1" or (epsg == 4326)
    return gi


def local(gi, x, y):
    """World -> grid coordinates (m along the rows, n along the columns, origin x0, y0)."""
    r = math.radians(gi["rotation"])
    c, s = math.cos(r), math.sin(r)
    dx, dy = x - gi["x0"], y - gi["y0"]
    return dx * c + dy * s, -dx * s + dy * c


def world(gi, a, b):
    r = math.radians(gi["rotation"])
    c, s = math.cos(r), math.sin(r)
    return gi["x0"] + a * c - b * s, gi["y0"] + a * s + b * c


def read_max_depth(map_path: Path, inp: Path | None) -> dict:
    params = parse_inp(read_text(inp)) if inp else {}
    try:
        nc = NcFile(map_path)
    except ValueError as e:
        sys.exit(str(e))
    try:
        gi = _grid_from_nc(nc, params)
        size = gi["mmax"] * gi["nmax"]

        def frames(name):
            fill = nc.vars[name].get("attrs", {}).get("_FillValue")
            raw = nc.read(name)
            k = max(1, len(raw) // size)
            out = [None] * size
            for f in range(k):
                base = f * size
                for i in range(size):
                    v = raw[base + i]
                    if v is None or v != v or v <= -9999 or (fill is not None and v == fill):
                        continue
                    if out[i] is None or v > out[i]:
                        out[i] = float(v)
            return out, k

        if "hmax" in nc.vars:
            depth, nfr = frames("hmax")
            source = "hmax"
            zb = frames("zb")[0] if "zb" in nc.vars else None
        elif "zsmax" in nc.vars and "zb" in nc.vars:
            zsmax, nfr = frames("zsmax")
            zb = frames("zb")[0]
            depth = [(a - b) if a is not None and b is not None else None for a, b in zip(zsmax, zb)]
            source = "zsmax - zb"
        else:
            sys.exit(f"{map_path.name} has neither hmax nor zsmax + zb (set storetzsmax / dtmaxout in sfincs.inp)")
        if zb is not None:   # active cells: zb is written for every active cell
            depth = [d if z is not None else None for d, z in zip(depth, zb)]
            depth = [0.0 if (d is None and z is not None) else d for d, z in zip(depth, zb)]
        times = None
        if "time" in nc.vars:
            t = nc_times(nc)
            if t:
                times = (t[0], t[-1])
    finally:
        nc.close()
    tstart, tstop = parse_time(params.get("tstart")), parse_time(params.get("tstop"))
    if not (tstart and tstop) and times:
        tstart, tstop = times
    return {"gi": gi, "depth": depth, "source": source, "frames": nfr, "subgrid": bool(params.get("sbgfile")),
            "period": (tstart, tstop), "params": params}


def read_max_depth_bathy(map_path: Path, inp: Path | None, bathy, aoi=None, where=None, aoi_crs=None, min_depth=0.05) -> dict:
    """As read_max_depth(), for the pixels of the raster ``bathy``: zsmax of the cell minus the raster. The grid is
    limited to the active cells, or to ``aoi``. ``bathy`` and ``notes`` are added to the result."""
    import numpy as np
    from .sfani import _bathy_notes, _cells, _clean, read_bathy      # sfani imports this module
    params = parse_inp(read_text(inp)) if inp else {}
    try:
        nc = NcFile(map_path)
    except ValueError as e:
        sys.exit(str(e))
    try:
        gi = _grid_from_nc(nc, params)
        if not ("zsmax" in nc.vars and "zb" in nc.vars):
            sys.exit(f"--bathy needs zsmax and zb in {map_path.name} (set storetzsmax / dtmaxout in sfincs.inp)")
        shape = (-1, gi["nmax"], gi["mmax"])
        frames = _clean(nc, "zsmax", nc.ds["zsmax"][:]).reshape(shape)
        level = np.fmax.reduce(frames, axis=0)
        zb = _clean(nc, "zb", nc.ds["zb"][:]).reshape(shape)[0]
        times = nc_times(nc)
    finally:
        nc.close()
    sub = read_bathy(bathy, gi, _cells(gi, np.isfinite(zb), aoi, where, aoi_crs))
    m0, m1, n0, n1 = sub["cells"]
    level, zb = level[n0:n1 + 1, m0:m1 + 1], zb[n0:n1 + 1, m0:m1 + 1]

    def pixels(a):
        return a.repeat(sub["ry"], 0).repeat(sub["rx"], 1)
    depth = pixels(level) - sub["z"]
    notes = _bathy_notes(sub, zb, level - zb, depth, min_depth, "zsmax")
    active = pixels(np.isfinite(zb)) & np.isfinite(sub["z"])
    depth = np.where(active, np.nan_to_num(depth, nan=0.0), np.nan)
    tstart, tstop = parse_time(params.get("tstart")), parse_time(params.get("tstop"))
    if not (tstart and tstop) and times:
        tstart, tstop = times[0], times[-1]
    return {"gi": sub["gi"], "depth": [None if v != v else v for v in depth.ravel().tolist()], "source": f"zsmax - {sub['file']}",
            "frames": len(frames), "subgrid": bool(params.get("sbgfile")), "period": (tstart, tstop), "params": params,
            "bathy": sub, "notes": notes}


# --------------------------------------------------------------------------- #
# Region of interest
# --------------------------------------------------------------------------- #
def read_dbf(path: Path) -> list[dict]:
    b = path.read_bytes()
    if len(b) < 32:
        return []
    n = int.from_bytes(b[4:8], "little")
    hl, rl = int.from_bytes(b[8:10], "little"), int.from_bytes(b[10:12], "little")
    enc = "utf-8"
    cpg = path.with_suffix(".cpg")
    if cpg.is_file():
        e = cpg.read_text(errors="replace").strip().lower()
        enc = {"utf8": "utf-8", "utf-8": "utf-8", "big5": "big5", "cp950": "cp950"}.get(e, e or "utf-8")
    fields, i = [], 32
    while i + 32 <= hl and b[i] != 0x0D:
        fields.append((b[i:i + 11].split(b"\0")[0].decode("latin-1"), chr(b[i + 11]), b[i + 16]))
        i += 32
    rows, off = [], hl
    for _ in range(n):
        rec = b[off:off + rl]
        off += rl
        d, p = {}, 1
        for name, typ, ln in fields:
            try:
                raw = rec[p:p + ln].decode(enc, "replace").strip()
            except LookupError:
                raw = rec[p:p + ln].decode("latin-1").strip()
            p += ln
            if typ in "NF" and raw:
                try:
                    v = float(raw)
                    raw = int(v) if v.is_integer() and "." not in raw else v
                except ValueError:
                    pass
            d[name] = raw
        rows.append(d)
    return rows


def _geojson_rings(geom) -> tuple[list, str]:
    t = (geom or {}).get("type")
    c = (geom or {}).get("coordinates")
    if t == "Polygon":
        return [[(p[0], p[1]) for p in ring] for ring in c], "polygon"
    if t == "MultiPolygon":
        return [[(p[0], p[1]) for p in ring] for poly in c for ring in poly], "polygon"
    if t == "GeometryCollection":
        rings = []
        for gg in geom.get("geometries", []):
            r, k = _geojson_rings(gg)
            if k == "polygon":
                rings += r
        return rings, "polygon" if rings else "other"
    return [], (t or "none").lower()


def read_roi(path: Path) -> dict:
    """Polygons of a shapefile or GeoJSON file: {'features': [{'props', 'rings'}], 'crs': text or None}."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        sys.exit(f"ROI file not found: {path}")
    feats, skipped, crs = [], 0, None
    if path.suffix.lower() == ".shp":
        if shp_kind(path) != "polygon":
            sys.exit(f"{path.name} holds {shp_kind(path)} shapes; the region of interest must be polygons")
        shapes = read_shp(path, max_shapes=1_000_000)
        dbf = path.with_suffix(".dbf")
        props = read_dbf(dbf) if dbf.is_file() else []
        for k, parts in enumerate(shapes):
            feats.append({"props": props[k] if k < len(props) else {}, "rings": parts})
        prj = path.with_suffix(".prj")
        crs = prj.read_text(errors="replace").strip() if prj.is_file() else None
    elif path.suffix.lower() in (".geojson", ".json"):
        data = json.loads(read_text(path))
        items = data.get("features") if data.get("type") == "FeatureCollection" else [data if data.get("type") == "Feature"
                                                                                       else {"geometry": data, "properties": {}}]
        for f in items or []:
            rings, kind = _geojson_rings(f.get("geometry"))
            if kind != "polygon":
                skipped += 1
                continue
            feats.append({"props": f.get("properties") or {}, "rings": rings})
        name = ((data.get("crs") or {}).get("properties") or {}).get("name", "")
        m = re.search(r"EPSG:+(\d+)", name)
        crs = f"EPSG:{m.group(1)}" if m else ("EPSG:4326" if "CRS84" in name else None)
        if crs is None:
            crs = "geojson-default"      # RFC 7946: WGS 84 longitude / latitude, unless the coordinates say otherwise
    else:
        sys.exit(f"{path.name}: the region of interest must be a shapefile (.shp) or GeoJSON (.geojson / .json)")
    if not feats:
        sys.exit(f"{path.name} has no polygons")
    return {"file": str(path), "name": path.name, "features": feats, "crs": crs, "skipped": skipped}


def _bbox(pts):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), max(xs), min(ys), max(ys)


def _overlap(a, b):
    return a[0] <= b[1] and b[0] <= a[1] and a[2] <= b[3] and b[2] <= a[3]


def _model_bbox(gi):
    W, H = gi["mmax"] * gi["dx"], gi["nmax"] * gi["dy"]
    return _bbox([world(gi, a, b) for a, b in ((0, 0), (W, 0), (W, H), (0, H))])


def align_roi(roi: dict, gi: dict, roi_crs: str | None = None) -> list[str]:
    """Bring the ROI into the model coordinates (reprojecting with pyproj if needed); returns notes."""
    notes = []
    pts = [p for f in roi["features"] for r in f["rings"] for p in r]
    mb = _model_bbox(gi)
    src = roi_crs or roi["crs"]
    if src == "geojson-default":
        b = _bbox(pts)
        src = "EPSG:4326" if (-180 <= b[0] and b[1] <= 180 and -90 <= b[2] and b[3] <= 90) else None
    dst = f"EPSG:{gi['epsg']}" if gi.get("epsg") else None
    if not roi_crs and _overlap(_bbox(pts), mb):
        return notes                     # same coordinates as the model
    if src and dst:
        try:
            from pyproj import CRS, Transformer
        except ImportError:
            sys.exit(f"{roi['name']} does not overlap the model and seems to be in another coordinate system ({src[:40]}); "
                     f"install pyproj to reproject it, or give the ROI in EPSG:{gi['epsg']}")
        try:
            scrs = CRS.from_user_input(src)
        except Exception as e:  # noqa: BLE001
            sys.exit(f"cannot read the coordinate system of {roi['name']}: {e}")
        if not scrs.equals(CRS.from_user_input(dst)):
            tr = Transformer.from_crs(scrs, CRS.from_user_input(dst), always_xy=True)
            for f in roi["features"]:
                f["rings"] = [[tuple(tr.transform(x, y)) for x, y in r] for r in f["rings"]]
            notes.append(f"ROI reprojected from {scrs.name} to {dst}")
        pts = [p for f in roi["features"] for r in f["rings"] for p in r]
    if not _overlap(_bbox(pts), mb):
        sys.exit(f"{roi['name']} does not overlap the model domain (model x {g(mb[0])}..{g(mb[1])}, y {g(mb[2])}..{g(mb[3])}); "
                 "check its coordinate system (--aoi-crs)")
    return notes


def select_features(roi: dict, where: str | None, name_field: str | None) -> list[dict]:
    feats = roi["features"]
    if where:
        if "=" not in where:
            sys.exit(f"cannot select features with '{where}': give FIELD=VALUE")
        fld, val = (s.strip() for s in where.split("=", 1))
        out = []
        for f in feats:
            key = next((k for k in f["props"] if k.lower() == fld.lower()), None)
            if key is None:
                continue
            v = f["props"][key]
            if str(v).strip().lower() == val.lower() or (isinstance(v, (int, float)) and _num(val) == v):
                out.append(f)
        if not out:
            fields = sorted({k for f in feats for k in f["props"]})
            sys.exit(f"no ROI feature with {fld} = {val} (fields: {', '.join(fields) or 'none'})")
        feats = out
    for k, f in enumerate(feats):
        props = f["props"]
        key = None
        if name_field:
            key = next((x for x in props if x.lower() == name_field.lower()), None)
        if key is None:
            key = next((x for x in props if x.lower() in ("name", "naam", "名稱", "label", "id", "fid", "objectid")), None)
        default = Path(roi["name"]).stem if len(feats) == 1 else f"feature {k + 1}"
        f["name"] = str(props[key]) if key is not None and str(props[key]).strip() else default
    return feats


def _num(s):
    try:
        return float(s)
    except ValueError:
        return None


def rasterize(rings, gi) -> bytearray:
    """Cells whose centre lies inside the polygon rings (even-odd rule: holes are cut out)."""
    mmax, nmax, dx, dy = gi["mmax"], gi["nmax"], gi["dx"], gi["dy"]
    buckets = defaultdict(list)
    for ring in rings:
        L = [local(gi, x, y) for x, y in ring]
        if len(L) < 3:
            continue
        if L[0] != L[-1]:
            L.append(L[0])
        for (a1, b1), (a2, b2) in zip(L, L[1:]):
            if b1 == b2:
                continue
            lo, hi = min(b1, b2), max(b1, b2)
            n0, n1 = max(0, math.ceil(lo / dy - 0.5)), min(nmax - 1, math.ceil(hi / dy - 0.5) - 1)
            for n in range(n0, n1 + 1):
                buckets[n].append((a1, b1, a2, b2))
    mask = bytearray(mmax * nmax)
    for n, edges in buckets.items():
        yc = (n + 0.5) * dy
        xs = sorted(a1 + (yc - b1) * (a2 - a1) / (b2 - b1) for a1, b1, a2, b2 in edges)
        for i in range(0, len(xs) - 1, 2):
            m0, m1 = max(0, math.ceil(xs[i] / dx - 0.5)), min(mmax - 1, math.ceil(xs[i + 1] / dx - 0.5) - 1)
            if m1 >= m0:
                mask[n * mmax + m0:n * mmax + m1 + 1] = b"\x01" * (m1 - m0 + 1)
    return mask


# --------------------------------------------------------------------------- #
# Extraction and statistics
# --------------------------------------------------------------------------- #
def class_edges(classes, min_depth):
    cl = sorted(set(classes or DEFAULT_CLASSES))
    return [min_depth] + [c for c in cl if c > min_depth + 1e-12]


def _stats(depth, region, cell_area, min_depth, edges) -> dict:
    cells = wet = 0
    vol = s = 0.0
    dmax = None
    per = [0] * len(edges)
    for i, d in enumerate(depth):
        if d is None or (region is not None and not region[i]):
            continue
        cells += 1
        if d >= min_depth:
            wet += 1
            s += d
            dmax = d if dmax is None or d > dmax else dmax
            k = len(edges) - 1
            while k > 0 and d < edges[k]:
                k -= 1
            per[k] += 1
    vol = s * cell_area
    return {"active_cells": cells, "active_area_km2": cells * cell_area / 1e6, "flooded_cells": wet,
            "flooded_area_km2": wet * cell_area / 1e6, "flooded_pct": 100 * wet / cells if cells else 0.0,
            "max_depth": dmax, "mean_depth": s / wet if wet else None, "volume_m3": vol,
            "class_area_km2": [c * cell_area / 1e6 for c in per]}


def class_labels(edges, unit="m"):
    out = [f"{g(a)} - {g(b)} {unit}" for a, b in zip(edges, edges[1:])]
    return out + [f"> {g(edges[-1])} {unit}"]


def extract(model: str, roi: str | None = None, where: str | None = None, min_depth: float = 0.05, classes=None,
            clip: bool = True, roi_crs: str | None = None, name_field: str | None = None, bathy=None) -> dict:
    """Maximum flood depth of a SFINCS run, optionally limited to a region of interest. With a raster ``bathy`` the
    depth, the grid and the statistics are those of the raster pixels."""
    mp, inp = find_map(model)
    if bathy:
        d = read_max_depth_bathy(mp, inp, bathy, *((roi, where, roi_crs) if clip else (None, None, None)), min_depth)
    else:
        d = read_max_depth(mp, inp)
    res = _assemble(mp, inp, d, roi, where, min_depth, classes, clip, roi_crs, name_field)
    res["bathy"] = d.get("bathy")
    res["notes"] += d.get("notes", [])
    return res


def _assemble(mp, inp, d, roi=None, where=None, min_depth=0.05, classes=None, clip=True, roi_crs=None, name_field=None) -> dict:
    """Statistics, ROI and crop window of a depth grid ``d`` as given by read_max_depth()."""
    gi = d["gi"]
    depth = d["depth"]
    notes = []
    if d["frames"] > 1:
        notes.append(f"maximum of {d['frames']} timemax frames")
    cell_area = gi["dx"] * gi["dy"]
    if gi["geographic"]:
        lat = world(gi, gi["mmax"] * gi["dx"] / 2, gi["nmax"] * gi["dy"] / 2)[1]
        cell_area *= 111320.0 * 110574.0 * math.cos(math.radians(lat))
    edges = class_edges(classes, min_depth)
    region, feats, roi_info = None, [], None
    if roi:
        R = read_roi(Path(roi))
        notes += align_roi(R, gi, roi_crs)
        feats = select_features(R, where, name_field)
        region = bytearray(len(depth))
        for f in feats:
            f["mask"] = rasterize(f["rings"], gi)
            for i, v in enumerate(f["mask"]):
                if v:
                    region[i] = 1
            f["stats"] = _stats(depth, f["mask"], cell_area, min_depth, edges)
            if not f["stats"]["active_cells"]:
                notes.append(f"ROI feature '{f['name']}' covers no active model cell")
        if R["skipped"]:
            notes.append(f"{R['skipped']} non-polygon feature(s) in {R['name']} ignored")
        roi_info = {"file": R["file"], "name": R["name"], "where": where, "features": len(feats)}
        if not any(region[i] and depth[i] is not None for i in range(len(depth))):
            sys.exit(f"{R['name']} covers no active cell of the model")
    total = _stats(depth, region, cell_area, min_depth, edges)
    # crop window in grid indices
    use = region if (roi and clip) else None
    mmax = gi["mmax"]
    ms, ns = [], []
    for i, v in enumerate(depth):
        if v is not None and (use is None or use[i]):
            ns.append(i // mmax)
            ms.append(i % mmax)
    window = (min(ms), max(ms), min(ns), max(ns)) if ms else (0, mmax - 1, 0, gi["nmax"] - 1)
    if roi and clip:   # extend the window to the whole ROI outline so it is drawn complete
        pts = [local(gi, x, y) for f in feats for r in f["rings"] for x, y in r]
        a0, a1, b0, b1 = _bbox(pts)
        window = (max(0, min(window[0], int(a0 // gi["dx"]))), min(mmax - 1, max(window[1], int(a1 // gi["dx"]))),
                  max(0, min(window[2], int(b0 // gi["dy"]))), min(gi["nmax"] - 1, max(window[3], int(b1 // gi["dy"]))))
    shown = depth if use is None else [v if use[i] else None for i, v in enumerate(depth)]
    folder = mp.parent
    return {"name": folder.name, "folder": str(folder), "map": str(mp), "inp": str(inp) if inp else None, "gi": gi,
            "source": d["source"], "subgrid": d["subgrid"], "period": d["period"], "min_depth": min_depth, "edges": edges,
            "cell_area": cell_area, "depth": shown, "window": window, "clip": bool(roi and clip), "roi": roi_info,
            "features": feats, "region": region, "stats": total, "notes": notes, "params": d["params"]}


# --------------------------------------------------------------------------- #
# Raster and CSV output
# --------------------------------------------------------------------------- #
def _window_rows(res, wet_only=True):
    """Rows of the cropped depth grid, top row first; None = no data."""
    gi, (m0, m1, n0, n1) = res["gi"], res["window"]
    dep, md, mmax = res["depth"], res["min_depth"], gi["mmax"]
    rows = []
    for n in range(n1, n0 - 1, -1):
        base = n * mmax
        rows.append([v if v is not None and (not wet_only or v >= md) else None for v in dep[base + m0:base + m1 + 1]])
    return rows


def _geotiff(path: Path, rows, transform, epsg, geographic):
    H, W = len(rows), len(rows[0])
    raw = b"".join(struct.pack(f"<{W}f", *[NODATA if v is None else v for v in r]) for r in rows)
    data = zlib.compress(raw, 6)
    nodata = (str(int(NODATA)) + "\0").encode()
    keys = [1, 1, 0, 2, 1024, 0, 1, 2 if geographic else 1, 1025, 0, 1, 1]      # header (version, revision, minor, key count), keys
    if epsg:
        keys += [2048 if geographic else 3072, 0, 1, int(epsg)]
        keys[3] = 3
    tags = [(256, 4, [W]), (257, 4, [H]), (258, 3, [32]), (259, 3, [8]), (262, 3, [1]), (273, 4, [0]), (277, 3, [1]),
            (278, 4, [H]), (279, 4, [len(data)]), (284, 3, [1]), (339, 3, [3])]
    if transform[0] is not None:
        tags += [(33550, 12, transform[0]), (33922, 12, transform[1])]
    else:
        tags.append((34264, 12, transform[2]))
    tags += [(34735, 3, keys), (42113, 2, nodata)]
    tags.sort(key=lambda t: t[0])
    fmt = {3: "H", 4: "I", 12: "d"}
    ifd_off = 8
    ifd_len = 2 + 12 * len(tags) + 4
    extra_off = ifd_off + ifd_len
    extra = b""
    entries = []
    for tag, typ, val in tags:
        n = len(val)
        payload = val if typ == 2 else struct.pack(f"<{n}{fmt[typ]}", *val)
        entries.append([tag, typ, n, payload])
    # place payloads that do not fit in 4 bytes after the IFD, then the image data
    for e in entries:
        if len(e[3]) > 4:
            e.append(extra_off + len(extra))
            extra += e[3] + (b"\0" if len(e[3]) % 2 else b"")
    data_off = extra_off + len(extra)
    out = bytearray(b"II*\0" + struct.pack("<I", ifd_off) + struct.pack("<H", len(entries)))
    for e in entries:
        tag, typ, n, payload = e[:4]
        if tag == 273:
            payload = struct.pack("<I", data_off)
        if len(payload) > 4:
            out += struct.pack("<HHII", tag, typ, n, e[4])
        else:
            out += struct.pack("<HHI", tag, typ, n) + payload.ljust(4, b"\0")
    out += struct.pack("<I", 0) + extra + data
    path.write_bytes(bytes(out))


def write_raster(res, path) -> Path:
    """Maximum depth of the shown cells (dry / outside cells: nodata) as GeoTIFF (.tif) or ESRI ASCII grid (.asc)."""
    path = Path(path)
    gi, (m0, _, n0, n1) = res["gi"], res["window"]
    rows = _window_rows(res)
    if path.suffix.lower() == ".asc":
        if gi["rotation"] or abs(gi["dx"] - gi["dy"]) > 1e-9:
            sys.exit("an ASCII grid needs a non-rotated grid with square cells; write a GeoTIFF (.tif) instead")
        xll, yll = gi["x0"] + m0 * gi["dx"], gi["y0"] + n0 * gi["dy"]
        lines = [f"ncols {len(rows[0])}", f"nrows {len(rows)}", f"xllcorner {xll!r}", f"yllcorner {yll!r}", f"cellsize {gi['dx']!r}",
                 f"NODATA_value {g(NODATA)}"]
        lines += [" ".join(g(NODATA) if v is None else f"{v:.4f}" for v in r) for r in rows]
        path.write_text("\n".join(lines) + "\n")
        if gi.get("epsg"):
            _write_prj(path, gi["epsg"])
    elif path.suffix.lower() in (".tif", ".tiff"):
        tlx, tly = world(gi, m0 * gi["dx"], (n1 + 1) * gi["dy"])
        if gi["rotation"]:
            r = math.radians(gi["rotation"])
            A, B, D, E = gi["dx"] * math.cos(r), gi["dy"] * math.sin(r), gi["dx"] * math.sin(r), -gi["dy"] * math.cos(r)
            tr = (None, None, [A, B, 0, tlx, D, E, 0, tly, 0, 0, 0, 0, 0, 0, 0, 1])
        else:
            tr = ([gi["dx"], gi["dy"], 0.0], [0.0, 0.0, 0.0, tlx, tly, 0.0], None)
        _geotiff(path, rows, tr, gi.get("epsg"), gi["geographic"])
    else:
        sys.exit("--raster must end in .tif or .asc")
    return path


def _write_prj(path: Path, epsg):
    try:
        from pyproj import CRS
        path.with_suffix(".prj").write_text(CRS.from_epsg(int(epsg)).to_wkt("WKT1_ESRI"))
    except Exception:  # noqa: BLE001 - the .prj is a convenience only
        pass


def write_csv(res, path) -> Path:
    path = Path(path)
    labels = class_labels(res["edges"])
    head = ["region", "active_cells", "active_area_km2", "flooded_cells", "flooded_area_km2", "flooded_pct", "max_depth_m",
            "mean_depth_m", "volume_m3"] + [f"area_km2 {lab}" for lab in labels]
    regions = [(f["name"], f["stats"]) for f in res["features"]]
    regions.append(("all ROI features" if res["features"] else "model domain", res["stats"]))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        for name, s in regions:
            w.writerow([name, s["active_cells"], round(s["active_area_km2"], 6), s["flooded_cells"], round(s["flooded_area_km2"], 6),
                        round(s["flooded_pct"], 3), "" if s["max_depth"] is None else round(s["max_depth"], 4),
                        "" if s["mean_depth"] is None else round(s["mean_depth"], 4), round(s["volume_m3"], 1)]
                       + [round(a, 6) for a in s["class_area_km2"]])
    return path


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def _hex(c):
    return tuple(int(c[k:k + 2], 16) for k in (1, 3, 5))


def _colours(n):
    """n colours along the sequential blue ramp, without its pale steps (too close to water on the basemap)."""
    ramp = RAMP
    if n == 1:
        return [ramp[len(ramp) // 2]]
    out = []
    for k in range(n):
        x = k / (n - 1) * (len(ramp) - 1)
        i = min(int(x), len(ramp) - 2)
        f = x - i
        a, b = _hex(ramp[i]), _hex(ramp[i + 1])
        out.append("#%02x%02x%02x" % tuple(round(a[j] * (1 - f) + b[j] * f) for j in range(3)))
    return out


def _nice(target):
    if target <= 0:
        return 1.0
    e = 10 ** math.floor(math.log10(target))
    for k in (5, 2, 1):
        if k * e <= target:
            return k * e
    return e


def _view(res):
    """World bounding box of the map frame: right around the ROI when clipped to it, else with a small margin."""
    pad = 0.0 if res["clip"] else 0.03
    gi, (m0, m1, n0, n1) = res["gi"], res["window"]
    pts = [world(gi, a * gi["dx"], b * gi["dy"]) for a, b in ((m0, n0), (m1 + 1, n0), (m1 + 1, n1 + 1), (m0, n1 + 1))]
    if res["features"]:
        rp = [p for f in res["features"] for r in f["rings"] for p in r]
        if res["clip"]:
            pts = rp
        else:
            pts += rp
    x0, x1, y0, y1 = _bbox(pts)
    p = max(x1 - x0, y1 - y0) * pad
    return x0 - p, x1 + p, y0 - p, y1 + p


def _shown_edges(res, transparent_below):
    """Class edges of the figure: depths below the first one are transparent."""
    lo = max(transparent_below, res["min_depth"])
    return [lo] + [e for e in res["edges"] if e > lo + 1e-12]


def _blocked(img) -> bool:
    """OpenStreetMap refuses clients with an 'Access blocked' picture: the same, not plain, image for every tile."""
    first = img[:256, :256]
    tiles = [img[i:i + 256, j:j + 256] for i in range(0, img.shape[0], 256) for j in range(0, img.shape[1], 256)]
    return len(tiles) > 1 and bool((first != first[0, 0]).any()) and all(
        t.shape == first.shape and bool((t == first).all()) for t in tiles)


def _basemap(res, view, pixels=1100):
    """OpenStreetMap image of the view in the model coordinates: (rgba array, (x0, x1, y0, y1)), or None with a warning."""
    epsg = res["gi"].get("epsg") or (4326 if res["gi"]["geographic"] else None)
    if not epsg:
        print("warning: no basemap: the model has no EPSG code (epsg in sfincs.inp)", file=sys.stderr)
        return None
    try:
        import contextily as cx
        from rasterio.warp import transform_bounds
    except ImportError:
        print("warning: no basemap: contextily is not installed (pip install contextily)", file=sys.stderr)
        return None
    try:
        cx.tile.USER_AGENT = OSM_USER_AGENT
        if hasattr(cx, "set_cache_dir"):
            OSM_CACHE.mkdir(parents=True, exist_ok=True)
            cx.set_cache_dir(str(OSM_CACHE))
        crs = f"EPSG:{int(epsg)}"
        w, s, e, n = transform_bounds(crs, "EPSG:3857", view[0], view[2], view[1], view[3])
        # zoom level at which the longest side is about ``pixels`` wide (256-pixel tiles)
        zoom = round(math.log2(pixels / 256 * 2 * math.pi * 6378137.0 / max(e - w, n - s)))
        img, ext = cx.bounds2img(w, s, e, n, zoom=min(19, max(0, zoom)), source=cx.providers.OpenStreetMap.Mapnik)
        if _blocked(img):
            cx.tile.memory.clear(warn=False)          # do not keep the refusals in the cache
            raise ConnectionError("OpenStreetMap refused the tiles (https://wiki.openstreetmap.org/wiki/Blocked_tiles)")
        return cx.warp_tiles(img, ext, t_crs=crs)
    except Exception as err:  # noqa: BLE001 - offline, blocked or outside the map: the figure is still useful
        print(f"warning: no basemap: {type(err).__name__}: {err}", file=sys.stderr)
        return None


def _metres_per_unit(res, y):
    return 111320.0 * math.cos(math.radians(y)) if res["gi"]["geographic"] else 1.0


def _scale(res, view):
    """(length in map units, label, number of segments) of a scale bar about a quarter of the map wide."""
    x0, x1, y0, y1 = view
    mpu = _metres_per_unit(res, (y0 + y1) / 2)
    L = _nice((x1 - x0) * mpu / 4)
    if L >= 1000:
        lab = [f"{g(L / 1000 * k / 2)}" for k in range(3)]
        unit = "km"
    else:
        lab = [f"{g(L * k / 2)}" for k in range(3)]
        unit = "m"
    return L / mpu, lab, unit


def _title(res, title):
    name = title or f"{res['name']}: maximum flood depth"
    t0, t1 = res["period"]
    sub = []
    if t0 and t1:
        sub.append(f"{t0:%Y-%m-%d %H:%M} to {t1:%Y-%m-%d %H:%M}")
    if res["roi"]:
        sub.append(f"region of interest: {res['roi']['name']}" + (f" ({res['roi']['where']})" if res["roi"]["where"] else ""))
    return name, " | ".join(sub)


def _source_note(res):
    """What the depth is measured from, when that is not one bed level per cell."""
    if res.get("bathy"):
        return f" ({g(res['gi']['dx'])} m pixels)"
    return " (zb: lowest subgrid level of the cell)" if res["subgrid"] and res["source"] != "hmax" else ""


def _footer(res):
    s = res["stats"]
    parts = [f"flooded area (depth >= {g(res['min_depth'])} m): {g(s['flooded_area_km2'], 4)} km²"
             f" of {g(s['active_area_km2'], 4)} km² ({s['flooded_pct']:.1f}%)",
             f"max {g(s['max_depth'], 3)} m, mean {g(s['mean_depth'], 3)} m" if s["max_depth"] is not None else "no flooded cells"]
    src = f"depth = {res['source']}" + _source_note(res)
    crs = f"EPSG:{res['gi']['epsg']}" if res["gi"].get("epsg") else ""
    return " | ".join(parts), " | ".join(x for x in (src, crs, Path(res["map"]).name) if x)


def plot(res, out, title=None, dpi=200, continuous=False, vmax=None, show_domain=False, obs=False, width=10.0,
         basemap=True, transparent_below=TRANSPARENT_BELOW, outline=False) -> Path:
    """Write the figure; .svg is written without matplotlib. Depths below ``transparent_below`` (m) are not
    coloured (``show_domain`` greys them); ``basemap`` draws OpenStreetMap underneath;
    ``outline`` draws the ROI polygons (always drawn when the ROI is not clipped)."""
    out = Path(out)
    if out.suffix.lower() == ".svg":
        out.write_text(_svg(res, title, continuous, vmax, show_domain, obs, basemap, transparent_below, outline), encoding="utf-8")
        return out
    if not importlib.util.find_spec("matplotlib"):
        sys.exit(f"{out.suffix} figures need matplotlib (pip install matplotlib); write an .svg figure instead")
    fig = _draw(res, (*_title(res, title), *_footer(res), "maximum flood depth (m)"), continuous, vmax, show_domain, obs, width,
                basemap, transparent_below, outline)[0]
    fig.savefig(out, dpi=dpi, facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return out


def _draw(res, texts, continuous=False, vmax=None, show_domain=False, obs=False, width=10.0, basemap=True,
          transparent_below=TRANSPARENT_BELOW, outline=False):
    """matplotlib figure of the depth grid: (figure, map axes, depth image, subtitle text).
    ``texts``: title, subtitle, two footer lines and the label of the colour bar."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
    from matplotlib.patches import Rectangle
    name, sub, f1, f2, depth_label = texts
    gi, (m0, m1, n0, n1) = res["gi"], res["window"]
    rows_all = _window_rows(res, wet_only=False)
    A = np.array([[np.nan if v is None else v for v in r] for r in rows_all], dtype=float)
    edges = _shown_edges(res, transparent_below)
    wet = np.where(A >= edges[0], A, np.nan)
    dry = np.where(np.isfinite(A) & ~(A >= edges[0]), 1.0, np.nan)
    view = _view(res)
    vw, vh = view[1] - view[0], view[3] - view[2]
    aspect = 1.0 / math.cos(math.radians((view[2] + view[3]) / 2)) if gi["geographic"] else 1.0
    mh = min(max(width * 0.78 * vh * aspect / vw, 3.0), 13.0)
    top_in, bot_in = 0.8, 1.05
    H = mh + top_in + bot_in
    fig = plt.figure(figsize=(width, H))
    ax = fig.add_axes([0.08, bot_in / H, 0.78, mh / H])
    cax = fig.add_axes([0.885, bot_in / H + mh / H * 0.25, 0.022, mh / H * 0.5])
    tiles = _basemap(res, view) if basemap else None
    if tiles:
        ax.imshow(tiles[0], extent=tiles[1], origin="upper", interpolation="bilinear", zorder=0)
        ax.text(0.995, 0.006, OSM_CREDIT, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color="#333", zorder=7,
                bbox={"boxstyle": "square,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.75})
    if continuous:
        top = vmax or (float(np.nanpercentile(wet, 99)) if np.isfinite(wet).any() else edges[0] + 1)
        cmap = LinearSegmentedColormap.from_list("depth", RAMP)
        norm = None
        kw = {"cmap": cmap, "vmin": edges[0], "vmax": max(top, edges[0] + 0.01)}
    else:
        cols = _colours(len(edges))
        cmap = ListedColormap(cols)                          # last colour: the open class above the top edge
        norm = BoundaryNorm(edges, len(cols), extend="max")
        kw = {"cmap": cmap, "norm": norm}
    if gi["rotation"]:
        r = math.radians(gi["rotation"])
        aa, bb = np.meshgrid(np.arange(m0, m1 + 2) * gi["dx"], np.arange(n1 + 1, n0 - 1, -1) * gi["dy"])
        X = gi["x0"] + aa * math.cos(r) - bb * math.sin(r)
        Y = gi["y0"] + aa * math.sin(r) + bb * math.cos(r)
        if show_domain:
            ax.pcolormesh(X, Y, dry, cmap=ListedColormap([DRY]), shading="flat", rasterized=True)
        im = ax.pcolormesh(X, Y, wet, shading="flat", rasterized=True, **kw)
    else:
        ext = [gi["x0"] + m0 * gi["dx"], gi["x0"] + (m1 + 1) * gi["dx"], gi["y0"] + n0 * gi["dy"], gi["y0"] + (n1 + 1) * gi["dy"]]
        if show_domain:
            ax.imshow(dry, extent=ext, origin="upper", interpolation="nearest", cmap=ListedColormap([DRY]))
        im = ax.imshow(wet, extent=ext, origin="upper", interpolation="nearest", **kw)
    for f in res["features"]:
        for ring in f["rings"] if outline or not res["clip"] else ():
            xs, ys = [p[0] for p in ring], [p[1] for p in ring]
            if ring[0] != ring[-1]:
                xs.append(ring[0][0])
                ys.append(ring[0][1])
            ax.plot(xs, ys, color=ROI_COLOUR, lw=1.3, clip_on=not res["clip"])     # clipped: it touches the frame
        if len(res["features"]) > 1:
            cx, cy = _label_point(f)
            ax.text(cx, cy, f["name"], fontsize=8, ha="center", va="center", color=ROI_COLOUR,
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.7})
    if obs:
        for p in _obs_points(res, view):
            ax.plot(p["x"], p["y"], "o", ms=4.5, mfc=SERIES[6], mec="white", mew=0.8)
            ax.annotate(p["name"], (p["x"], p["y"]), xytext=(4, 4), textcoords="offset points", fontsize=7, color="#1d2433")
    ax.set_xlim(view[0], view[1])
    ax.set_ylim(view[2], view[3])
    ax.set_aspect(aspect)
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.tick_params(labelsize=7.5, direction="out", length=4)
    for lab in ax.get_yticklabels():
        lab.set_rotation(90)
        lab.set_va("center")
    unit = "°" if gi["geographic"] else "m"
    crs = f"EPSG:{gi['epsg']}" if gi.get("epsg") else ""
    ax.set_xlabel(f"x ({unit}{', ' + crs if crs else ''})", fontsize=8)
    ax.set_ylabel(f"y ({unit})", fontsize=8)
    # scale bar
    L, labs, sunit = _scale(res, view)
    bx, by = view[0] + vw * 0.03, view[2] + vh * 0.045
    hgt = vh * 0.012
    ax.add_patch(Rectangle((bx - vw * 0.012, by - vh * 0.04), L + vw * 0.045, vh * 0.075, fc="white", ec="none", alpha=0.8, zorder=5))
    for k in range(4):
        ax.add_patch(Rectangle((bx + k * L / 4, by), L / 4, hgt, fc="black" if k % 2 == 0 else "white", ec="black", lw=0.6, zorder=6))
    for k, t in enumerate(labs):
        ax.text(bx + k * L / 2, by - hgt * 0.8, t, ha="center", va="top", fontsize=7.5, zorder=7)
    ax.text(bx + L + vw * 0.008, by + hgt / 2, sunit, ha="left", va="center", fontsize=7.5, zorder=7)
    # north arrow (the map is drawn in world coordinates, so north is up)
    ax.annotate("", xy=(0.955, 0.95), xytext=(0.955, 0.86), xycoords="axes fraction",
                arrowprops={"facecolor": "black", "edgecolor": "black", "width": 3, "headwidth": 10, "headlength": 10}, zorder=8)
    ax.text(0.955, 0.83, "N", transform=ax.transAxes, ha="center", va="top", fontsize=11, fontweight="bold", zorder=8)
    cb = fig.colorbar(im, cax=cax, extend="max")
    if not continuous:
        cb.set_ticks(edges)
        cb.set_ticklabels([g(e) for e in edges])
    cb.ax.tick_params(labelsize=8)
    cb.set_label(depth_label, fontsize=8.5)
    if edges[0] > 0:
        cax.text(0.5, -0.06, f"< {g(edges[0])} m:\n{'grey' if show_domain else 'transparent'}", transform=cax.transAxes, ha="center", va="top", fontsize=7, color="#555")
    fig.text(0.08, 1 - 0.14 / H, name, fontsize=13, fontweight="bold", va="top")
    subtitle = fig.text(0.08, 1 - 0.45 / H, sub, fontsize=9, color="#444", va="top")
    fig.text(0.08, 0.36 / H, f1, fontsize=8, color="#333", va="bottom")
    fig.text(0.08, 0.12 / H, f2, fontsize=7, color="#666", va="bottom")
    return fig, ax, im, subtitle


def _label_point(f):
    pts = max(f["rings"], key=len)
    x0, x1, y0, y1 = _bbox(pts)
    return (x0 + x1) / 2, (y0 + y1) / 2


def _obs_points(res, view):
    p = res["params"].get("obsfile")
    f = Path(res["folder"]) / p if p else None
    if not f or not f.is_file():
        return []
    pts = [o for o in read_xy(f) if view[0] <= o["x"] <= view[1] and view[2] <= o["y"] <= view[3]]
    if res["clip"] and res["region"] is not None:   # only the points inside the region of interest
        gi, keep = res["gi"], []
        for o in pts:
            a, b = local(gi, o["x"], o["y"])
            m, n = int(a // gi["dx"]), int(b // gi["dy"])
            if 0 <= m < gi["mmax"] and 0 <= n < gi["nmax"] and res["region"][n * gi["mmax"] + m]:
                keep.append(o)
        pts = keep
    return pts


def _svg_tiles(tiles, X, Y) -> str:
    """Basemap image of _basemap() as an SVG <image>."""
    img, (x0, x1, y0, y1) = tiles
    h, w = img.shape[:2]
    raw = b"".join(b"\0" + img[k].tobytes() for k in range(h))
    return (f'<image href="data:image/png;base64,{png_base64(w, h, raw)}" x="{X(x0):.2f}" y="{Y(y1):.2f}" width="{X(x1) - X(x0):.2f}" '
            f'height="{Y(y0) - Y(y1):.2f}" preserveAspectRatio="none"/>')


def _svg(res, title, continuous, vmax, show_domain, obs, basemap, transparent_below, outline) -> str:
    from html import escape as esc
    gi, (m0, m1, n0, n1) = res["gi"], res["window"]
    view = _view(res)
    vw, vh = view[1] - view[0], view[3] - view[2]
    MW = 820.0
    sc = MW / vw
    MH = vh * sc
    if MH > 900:
        sc = 900 / vh
        MW, MH = vw * sc, 900.0
    L, T = 70.0, 70.0
    Wt, Ht = L + MW + 130, T + MH + 80
    X = lambda x: L + (x - view[0]) * sc
    Y = lambda y: T + (view[3] - y) * sc
    edges = _shown_edges(res, transparent_below)
    rows = _window_rows(res, wet_only=False)
    md = edges[0]
    if continuous:
        wet = [v for r in rows for v in r if v is not None and v >= md]
        top = vmax or (sorted(wet)[int(0.99 * (len(wet) - 1))] if wet else md + 1)
        ramp = _colours(64)
        col = lambda v: ramp[min(63, max(0, int((v - md) / ((top - md) or 1) * 63)))]
    else:
        cols = _colours(len(edges))

        def col(v):
            k = len(edges) - 1
            while k > 0 and v < edges[k]:
                k -= 1
            return cols[k]
    dry = _hex(DRY)
    raw = bytearray()
    for r in rows:
        raw.append(0)
        for v in r:
            if v is None or (v < md and not show_domain):
                raw += b"\0\0\0\0"
            elif v < md:
                raw += bytes(dry) + b"\xff"
            else:
                raw += bytes(_hex(col(v))) + b"\xff"
    png = png_base64(len(rows[0]), len(rows), bytes(raw))
    wpx, hpx = (m1 - m0 + 1) * gi["dx"] * sc, (n1 - n0 + 1) * gi["dy"] * sc
    ox, oy = world(gi, m0 * gi["dx"], n0 * gi["dy"])
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {Wt:.0f} {Ht:.0f}" width="{Wt:.0f}" height="{Ht:.0f}" '
         f'font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="11">',
         f'<rect width="100%" height="100%" fill="white"/><clipPath id="mapclip"><rect x="{L}" y="{T}" width="{MW:.1f}" height="{MH:.1f}"/></clipPath>',
         '<g clip-path="url(#mapclip)">']
    tiles = _basemap(res, view) if basemap else None
    if tiles:
        o.append(_svg_tiles(tiles, X, Y))
    o.append(
         f'<image href="data:image/png;base64,{png}" x="0" y="{-hpx:.2f}" width="{wpx:.2f}" height="{hpx:.2f}" '
         f'preserveAspectRatio="none" style="image-rendering:pixelated" transform="translate({X(ox):.2f},{Y(oy):.2f}) rotate({-gi["rotation"]:g})"/>')
    if res["clip"]:   # the ROI outline touches the frame: do not cut it
        o.append("</g><g>")
    for f in res["features"]:
        for ring in f["rings"] if outline or not res["clip"] else ():
            o.append(f'<polygon points="{" ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in ring)}" fill="none" stroke="{ROI_COLOUR}" stroke-width="1.4"/>')
        if len(res["features"]) > 1:
            cx, cy = _label_point(f)
            o.append(f'<text x="{X(cx):.1f}" y="{Y(cy):.1f}" text-anchor="middle" font-size="10" fill="{ROI_COLOUR}" paint-order="stroke" '
                     f'stroke="white" stroke-width="3">{esc(f["name"])}</text>')
    if obs:
        for p in _obs_points(res, view):
            o.append(f'<circle cx="{X(p["x"]):.1f}" cy="{Y(p["y"]):.1f}" r="3.5" fill="{SERIES[6]}" stroke="white"/>'
                     f'<text x="{X(p["x"]) + 5:.1f}" y="{Y(p["y"]) - 5:.1f}" font-size="9" paint-order="stroke" stroke="white" stroke-width="3">{esc(p["name"])}</text>')
    o.append("</g>")
    o.append(f'<rect x="{L}" y="{T}" width="{MW:.1f}" height="{MH:.1f}" fill="none" stroke="#333"/>')
    # coordinate tick marks, outside the frame
    for lo, hi, horizontal in ((view[0], view[1], True), (view[2], view[3], False)):
        step = _nice((hi - lo) / 4)
        for k in range(math.ceil(lo / step), math.floor(hi / step) + 1):
            t = f"{k * step:.{max(0, -math.floor(math.log10(step)))}f}"
            if horizontal:
                p, q = X(k * step), T + MH
                o.append(f'<line x1="{p:.1f}" x2="{p:.1f}" y1="{q:.1f}" y2="{q + 5:.1f}" stroke="#333"/>'
                         f'<text x="{p:.1f}" y="{q + 16:.1f}" text-anchor="middle" font-size="10">{t}</text>')
            else:
                p, q = L, Y(k * step)
                o.append(f'<line x1="{p - 5:.1f}" x2="{p:.1f}" y1="{q:.1f}" y2="{q:.1f}" stroke="#333"/>'
                         f'<text transform="translate({p - 9:.1f},{q:.1f}) rotate(-90)" text-anchor="middle" font-size="10">{t}</text>')
    if tiles:
        o.append(f'<rect x="{L + MW - 152:.1f}" y="{T + MH - 14:.1f}" width="152" height="14" fill="white" fill-opacity=".75"/>'
                 f'<text x="{L + MW - 4:.1f}" y="{T + MH - 4:.1f}" text-anchor="end" font-size="9" fill="#333">{OSM_CREDIT}</text>')
    # scale bar
    Ls, labs, sunit = _scale(res, view)
    bx, by, bw = L + 16, T + MH - 28, Ls * sc
    o.append(f'<rect x="{bx - 8}" y="{by - 10}" width="{bw + 40:.1f}" height="34" fill="white" fill-opacity=".85"/>')
    for k in range(4):
        o.append(f'<rect x="{bx + k * bw / 4:.1f}" y="{by}" width="{bw / 4:.1f}" height="6" fill="{"black" if k % 2 == 0 else "white"}" stroke="black" stroke-width=".6"/>')
    for k, t in enumerate(labs):
        o.append(f'<text x="{bx + k * bw / 2:.1f}" y="{by + 18}" text-anchor="middle" font-size="10">{t}</text>')
    o.append(f'<text x="{bx + bw + 6:.1f}" y="{by + 6}" font-size="10">{sunit}</text>')
    # north arrow
    nx, ny = L + MW - 24, T + 18
    o.append(f'<path d="M{nx},{ny} l8,22 l-8,-6 l-8,6 z" fill="black"/><text x="{nx}" y="{ny + 36}" text-anchor="middle" font-weight="bold" font-size="13">N</text>')
    # legend
    lx, ly = L + MW + 18, T + 10
    o.append(f'<text x="{lx}" y="{ly}" font-weight="600">max. depth (m)</text>')
    if continuous:
        ramp = _colours(16)
        for k, c in enumerate(reversed(ramp)):
            o.append(f'<rect x="{lx}" y="{ly + 10 + k * 10}" width="16" height="10" fill="{c}"/>')
        o.append(f'<text x="{lx + 22}" y="{ly + 20}">{g(top)}+</text><text x="{lx + 22}" y="{ly + 170}">{g(md)}</text>')
        yy = ly + 185
    else:
        labs_c = class_labels(edges, "")
        for k, (c, t) in enumerate(zip(reversed(cols), reversed(labs_c))):
            o.append(f'<rect x="{lx}" y="{ly + 10 + k * 20}" width="16" height="14" fill="{c}"/><text x="{lx + 22}" y="{ly + 21 + k * 20}">{esc(t.strip())}</text>')
        yy = ly + 20 + len(cols) * 20
    if md > 0:
        fill, word = (DRY, "grey") if show_domain else ("none", "transparent")
        o.append(f'<rect x="{lx}" y="{yy}" width="16" height="14" fill="{fill}" stroke="#ccc"/><text x="{lx + 22}" y="{yy + 11}">&lt; {g(md)} ({word})</text>')
    if res["features"] and (outline or not res["clip"]):
        yy += 22
        o.append(f'<line x1="{lx}" x2="{lx + 16}" y1="{yy + 7}" y2="{yy + 7}" stroke="{ROI_COLOUR}" stroke-width="1.6"/><text x="{lx + 22}" y="{yy + 11}">ROI</text>')
    name, sub = _title(res, title)
    f1, f2 = _footer(res)
    o.append(f'<text x="{L}" y="28" font-size="17" font-weight="bold">{esc(name)}</text>')
    if sub:
        o.append(f'<text x="{L}" y="50" font-size="11" fill="#444">{esc(sub)}</text>')
    o.append(f'<text x="{L}" y="{T + MH + 40:.0f}" font-size="11" fill="#333">{esc(f1)}</text>')
    o.append(f'<text x="{L}" y="{T + MH + 60:.0f}" font-size="10" fill="#666">{esc(f2)}</text>')
    o.append("</svg>")
    return "".join(o)


# --------------------------------------------------------------------------- #
# Terminal
# --------------------------------------------------------------------------- #
def show(res):
    gi, s = res["gi"], res["stats"]
    print(f"\nSFINCS maximum flood depth: {res['name']}")
    print(f"  map file       : {res['map']}")
    print(f"  grid           : {gi['mmax']} x {gi['nmax']} {'pixels' if res.get('bathy') else 'cells'} of {g(gi['dx'])} x {g(gi['dy'])}"
          + (f", rotation {g(gi['rotation'])} deg" if gi["rotation"] else "") + (f", EPSG:{gi['epsg']}" if gi.get("epsg") else ""))
    print(f"  depth          : {res['source']}" + _source_note(res))
    t0, t1 = res["period"]
    if t0 and t1:
        print(f"  period         : {t0:%Y-%m-%d %H:%M} to {t1:%Y-%m-%d %H:%M}")
    if res["roi"]:
        r = res["roi"]
        print(f"  ROI            : {r['name']}, {r['features']} feature(s)" + (f" where {r['where']}" if r["where"] else "")
              + ("" if res["clip"] else " (outline only, not clipped)"))
    print(f"  flooded        : {g(s['flooded_area_km2'], 5)} km² of {g(s['active_area_km2'], 5)} km² ({s['flooded_pct']:.1f}%), "
          f"depth >= {g(res['min_depth'])} m")
    if s["max_depth"] is not None:
        print(f"  depth          : max {g(s['max_depth'])} m, mean {g(s['mean_depth'])} m, volume {g(s['volume_m3'], 6)} m3")
    print("  area by class  :")
    for lab, a in zip(class_labels(res["edges"]), s["class_area_km2"]):
        print(f"    {lab:<16} {a:10.4f} km²")
    if len(res["features"]) > 1:
        print("  per ROI feature:")
        w = max(len(f["name"]) for f in res["features"])
        for f in res["features"]:
            fs = f["stats"]
            print(f"    {f['name']:<{w}}  flooded {fs['flooded_area_km2']:9.4f} km² ({fs['flooded_pct']:5.1f}%)  max "
                  f"{g(fs['max_depth']) or '-'} m")
    for n in res["notes"]:
        print(f"  note: {n}")


# --------------------------------------------------------------------------- #
def main(argv=None, prog=None):
    ap = argparse.ArgumentParser(prog=prog, description="Maximum flood depth of a SFINCS run: figure with scale bar, raster and statistics.")
    ap.add_argument("model", help="SFINCS model folder (with sfincs_map.nc) or the sfincs_map.nc file")
    ap.add_argument("-o", "--out", metavar="FIG", help="figure file: .png / .pdf / .jpg (matplotlib) or .svg "
                    "(default: <model>_maxdepth[_subgrid][_roi].png in the model folder, .svg without matplotlib)")
    ap.add_argument("--bathy", metavar="FILE", help="bathymetry / elevation raster (GeoTIFF or other GDAL format, model coordinates and "
                    "datum): depth on its pixels (zsmax - bathymetry), the subgrid resolution, instead of one depth per cell")
    ap.add_argument("--aoi", metavar="FILE", help="region of interest (polygons, .shp or .geojson): extract and show only this region")
    ap.add_argument("--aoi-where", metavar="FIELD=VALUE", help="use only the ROI features whose attribute FIELD equals VALUE")
    ap.add_argument("--aoi-name", metavar="FIELD", help="attribute that names the ROI features (default: name / id)")
    ap.add_argument("--aoi-crs", metavar="CRS", help="coordinate system of the ROI file, e.g. EPSG:4326 (default: from .prj / GeoJSON)")
    ap.add_argument("--no-clip", action="store_true", help="with --aoi: show the whole domain with the ROI outline instead of clipping")
    ap.add_argument("--outline", action="store_true", help="with --aoi: draw the outline of the region (always drawn with --no-clip)")
    ap.add_argument("--min-depth", type=float, default=0.05, metavar="M", help="statistics and raster: cells shallower than this are dry (default 0.05 m)")
    ap.add_argument("--classes", metavar="LIST", help=f"depth class edges in m (default {','.join(g(c) for c in DEFAULT_CLASSES)})")
    ap.add_argument("--continuous", action="store_true", help="continuous colour scale instead of classes")
    ap.add_argument("--vmax", type=float, help="with --continuous: top of the colour scale (default: 99th percentile)")
    ap.add_argument("--title", help="figure title")
    ap.add_argument("--dpi", type=int, default=200, help="figure resolution (default 200)")
    ap.add_argument("--width", type=float, default=10.0, help="figure width in inches (default 10)")
    ap.add_argument("--transparent-below", type=float, default=TRANSPARENT_BELOW, metavar="M",
                    help=f"figure: depths below this are transparent (default {TRANSPARENT_BELOW} m); the statistics use --min-depth")
    ap.add_argument("--no-basemap", action="store_true", help="do not draw OpenStreetMap under the depth (needs internet)")
    ap.add_argument("--domain", action="store_true", help="draw the model cells below --transparent-below in grey instead")
    ap.add_argument("--obs", action="store_true", help="draw the observation points of sfincs.obs")
    ap.add_argument("--raster", metavar="FILE", help="also write the depth as GeoTIFF (.tif) or ESRI ASCII grid (.asc)")
    ap.add_argument("--csv", metavar="FILE", help="also write the statistics (per ROI feature) as CSV")
    ap.add_argument("--no-figure", action="store_true", help="only print the statistics (and write --raster / --csv)")
    ap.add_argument("--open", action="store_true", help="open the figure when done")
    a = ap.parse_args(argv)

    classes = None
    if a.classes:
        try:
            classes = [float(x) for x in a.classes.replace(";", ",").split(",") if x.strip()]
        except ValueError:
            ap.error("--classes must be numbers separated by commas")
    res = extract(a.model, a.aoi, a.aoi_where, a.min_depth, classes, clip=not a.no_clip, roi_crs=a.aoi_crs, name_field=a.aoi_name,
                  bathy=a.bathy)
    show(res)
    if not a.no_figure:
        if a.out:
            out = Path(a.out)
        else:
            ext = ".png" if importlib.util.find_spec("matplotlib") else ".svg"
            out = Path(res["folder"]) / f"{res['name']}_maxdepth{'_subgrid' if a.bathy else ''}{'_roi' if res['clip'] else ''}{ext}"
        plot(res, out, a.title, a.dpi, a.continuous, a.vmax, a.domain, a.obs, a.width, not a.no_basemap,
             a.transparent_below, a.outline)
        print(f"Figure written to {out.resolve()}")
        if a.open:
            import webbrowser
            webbrowser.open(out.resolve().as_uri())
    if a.raster:
        print(f"Raster written to {write_raster(res, a.raster).resolve()}")
    if a.csv:
        print(f"Statistics written to {write_csv(res, a.csv).resolve()}")


if __name__ == "__main__":
    main()
