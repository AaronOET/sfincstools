"""
Animate the flooding of a SFINCS run.

  sfani [MODEL] [--bathy FILE.tif] [--aoi FILE] [-o FILE.gif|FILE.mp4]

  MODEL     model folder or its sfincs_map.nc (default: current folder)
  --bathy   bathymetry / elevation raster of the subgrid tables: show the depth at its resolution
  --aoi     show only this area of interest (polygons, .shp or .geojson)
  -o        .gif, or .mp4 (needs ffmpeg); default <model>_flood[_subgrid][_aoi].gif in the model folder

One frame per map output time (dtmapout): the depth is ``h`` when SFINCS wrote it, otherwise
the water level minus the bed level (``zs - zb``). For subgrid models ``zb`` is the lowest
subgrid level of a cell, so the depth is the depth at the lowest point of the cell.

With --bathy the depth is ``zs`` minus the raster, for every raster pixel: the water level of a
cell is level over the cell, as in the subgrid method of SFINCS, and only the pixels below it are
wet. Give the raster the subgrid tables were made from (same datum, same burned-in channels); a
note tells where it differs from the bed level of the model.

The map looks like the figure of sfmfd: depth classes on OpenStreetMap, cropped to the area
of interest. Water shallower than --min-depth (0.3 m) is transparent and not counted in the
flooded area shown with every frame.

  sfani model --aoi area.shp
  sfani model --aoi zones.geojson --aoi-where name=east
  sfani model --bathy dem_5m.tif --aoi area.shp
  sfani model -o flood.mp4 --start "2017-07-29 12:00" --end "2017-07-31 00:00" --fps 8
"""
from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from ._sfmfd_io import NcFile, g, nc_times, parse_inp, parse_time, read_text
from .sfmfd import (DEFAULT_CLASSES, TRANSPARENT_BELOW, _assemble, _bbox, _draw, _grid_from_nc, _view, align_roi, find_map, local,
                    read_roi, select_features, world)

# H.264 encoders first: they play in browsers and PowerPoint
MP4_CODECS = ("libx264", "libopenh264", "h264_mf", "mpeg4")
MAX_PIXELS = 16_000_000      # --bathy: a larger map is sampled coarser than the raster
BED_TOLERANCE = 0.1          # --bathy: larger differences with the bed level of the model are reported (m)


# --------------------------------------------------------------------------- #
# Depth per output time
# --------------------------------------------------------------------------- #
def _clean(nc, name, a):
    """Array with NaN for the fill value (inactive or dry cells)."""
    a = np.asarray(a, dtype="f4")
    fill = nc.att(name, "_FillValue")
    bad = ~(a > -9999)
    return np.where(bad if fill is None else bad | (a == np.float32(fill)), np.nan, a)


def _cells(gi, active, aoi=None, where=None, aoi_crs=None):
    """Range of cells (m0, m1, n0, n1) with the active cells, or with the area of interest."""
    if aoi:
        roi = read_roi(Path(aoi))
        align_roi(roi, gi, aoi_crs)
        a0, a1, b0, b1 = _bbox([local(gi, x, y) for f in select_features(roi, where, None) for r in f["rings"] for x, y in r])
        m0, m1 = max(0, int(a0 // gi["dx"])), min(gi["mmax"] - 1, int(a1 // gi["dx"]))
        n0, n1 = max(0, int(b0 // gi["dy"])), min(gi["nmax"] - 1, int(b1 // gi["dy"]))
        if m0 <= m1 and n0 <= n1:
            return m0, m1, n0, n1
    n, m = np.nonzero(active)
    return (int(m.min()), int(m.max()), int(n.min()), int(n.max())) if m.size else (0, gi["mmax"] - 1, 0, gi["nmax"] - 1)


def read_bathy(path, gi, cells) -> dict:
    """Bed level of the raster at the pixels of the ``cells`` (m0, m1, n0, n1): every cell of the model is divided in
    ``rx`` x ``ry`` pixels of about the raster resolution. ``gi`` of the result is the grid of these pixels."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        sys.exit(f"bathymetry file not found: {path}")
    try:
        # before rasterio, which on Windows lets every folder of the PATH supply DLLs: an unrelated libexpat.dll breaks its import
        import xml.parsers.expat  # noqa: F401
        import rasterio
        from rasterio.windows import Window
    except ImportError as e:
        sys.exit(f"--bathy needs rasterio (pip install rasterio): {e}")
    m0, m1, n0, n1 = cells
    try:
        ds = rasterio.open(path)
    except rasterio.errors.RasterioIOError as e:
        sys.exit(f"cannot read the bathymetry {path.name}: {e}")
    with ds:
        epsg = ds.crs.to_epsg() if ds.crs else None
        if epsg and gi.get("epsg") and epsg != gi["epsg"]:
            sys.exit(f"{path.name} is in EPSG:{epsg}, the model in EPSG:{gi['epsg']}; reproject the bathymetry first")
        rx, ry = (max(1, round(d / r)) for d, r in zip((gi["dx"], gi["dy"]), ds.res))
        full = (rx, ry)
        shrink = math.sqrt((m1 - m0 + 1) * rx * (n1 - n0 + 1) * ry / MAX_PIXELS)
        if shrink > 1:
            rx, ry = max(1, int(rx / shrink)), max(1, int(ry / shrink))
        x0, y0 = world(gi, m0 * gi["dx"], n0 * gi["dy"])
        fine = dict(gi, x0=x0, y0=y0, dx=gi["dx"] / rx, dy=gi["dy"] / ry, mmax=(m1 - m0 + 1) * rx, nmax=(n1 - n0 + 1) * ry)
        # raster column and row of every pixel centre: a + b * i + c * j, for pixel i along m and j along n
        t = ~ds.transform

        def index(i, j):
            x, y = world(fine, (i + 0.5) * fine["dx"], (j + 0.5) * fine["dy"])
            return np.array([t.a * x + t.b * y + t.c, t.d * x + t.e * y + t.f])
        o = index(0, 0)
        di, dj = (index(fine["mmax"], 0) - o) / fine["mmax"], (index(0, fine["nmax"]) - o) / fine["nmax"]
        ends = np.array([o + a * di * fine["mmax"] + b * dj * fine["nmax"] for a in (0, 1) for b in (0, 1)])
        c0, r0 = np.maximum(np.floor(ends.min(0)).astype(int) - 1, 0)
        c1, r1 = np.minimum(np.ceil(ends.max(0)).astype(int) + 1, (ds.width, ds.height))
        if c0 >= c1 or r0 >= r1:
            sys.exit(f"{path.name} does not overlap the map; check its coordinate system")
        a = ds.read(1, window=Window(int(c0), int(r0), int(c1 - c0), int(r1 - r0)), masked=True)
        scale, offset = ds.scales[0], ds.offsets[0]
    a = a.astype("f4").filled(np.nan) * np.float32(scale) + np.float32(offset)
    i, z = np.arange(fine["mmax"]), np.full((fine["nmax"], fine["mmax"]), np.nan, "f4")
    for j in range(fine["nmax"]):
        # the small shift keeps centres on a pixel edge (even rx on an unaligned raster) from flipping with rounding
        col = np.floor(o[0] + di[0] * i + dj[0] * j + 1e-6).astype(int) - c0
        row = np.floor(o[1] + di[1] * i + dj[1] * j + 1e-6).astype(int) - r0
        ok = (col >= 0) & (col < a.shape[1]) & (row >= 0) & (row < a.shape[0])
        z[j, ok] = a[row[ok], col[ok]]
    if not np.isfinite(z).any():
        sys.exit(f"{path.name} has no bed level inside the map")
    return {"file": path.name, "z": z, "rx": rx, "ry": ry, "cells": cells, "gi": fine, "sampled": (rx, ry) != full}


def _over_cells(a, bathy, f):
    """``f`` (np.fmin, np.fmax) of the pixels of every cell."""
    rx, ry = bathy["rx"], bathy["ry"]
    return f.reduce(f.reduce(a.reshape(a.shape[0] // ry, ry, a.shape[1] // rx, rx), axis=3), axis=1)


def _bathy_notes(bathy, zb, cell_peak, peak, min_depth, level="zs"):
    """What the map does not show as SFINCS computed it: raster and model bed level differ."""
    notes, name = [], bathy["file"]
    if bathy["sampled"]:
        notes.append(f"{name} is sampled every {g(bathy['gi']['dx'])} m to keep the map below {MAX_PIXELS // 10**6} million pixels; "
                     "use --aoi for its full resolution")
    low = _over_cells(bathy["z"], bathy, np.fmin)
    active = np.isfinite(zb)
    gaps = int((active & ~np.isfinite(low)).sum())
    if gaps:
        notes.append(f"{name} has no data in {gaps} active cells; they stay empty")
    if not bathy["sampled"]:
        diff = zb - low
        lower, higher = int((diff < -BED_TOLERANCE).sum()), int((diff > BED_TOLERANCE).sum())
        if lower or higher:
            notes.append(f"{name} is not the bed of the model everywhere: the lowest level of {lower + higher} of {int(active.sum())} "
                         f"cells differs more than {g(BED_TOLERANCE)} m (model lower in {lower}, higher in {higher})")
    lost = int(((cell_peak >= min_depth) & ~(_over_cells(peak, bathy, np.fmax) >= min_depth)).sum())
    if lost:
        notes.append(f"{lost} cells flooded in the model ({level} - zb >= {g(min_depth)} m) have no flooded pixel on {name}")
    return notes


def _depths(map_path, source, indices, window=None, bathy=None):
    """Depth grid (row 0 = n 0; NaN = dry or inactive) of every output time in ``indices``; with ``bathy``, of its pixels."""
    if bathy:
        m0, m1, n0, n1 = window or (0, bathy["gi"]["mmax"] - 1, 0, bathy["gi"]["nmax"] - 1)
        cols, rows = np.arange(m0, m1 + 1) // bathy["rx"], np.arange(n0, n1 + 1) // bathy["ry"]
        z = bathy["z"][n0:n1 + 1, m0:m1 + 1]
        for a in _depths(map_path, "zs", indices, bathy["cells"]):
            yield a[rows][:, cols] - z
        return
    nc = NcFile(map_path)
    try:
        m0, m1, n0, n1 = window or (0, nc.dim("m") - 1, 0, nc.dim("n") - 1)
        cut = (slice(n0, n1 + 1), slice(m0, m1 + 1))
        zb = None if source in ("h", "zs") else _clean(nc, "zb", nc.ds["zb"][cut])
        name = "h" if source == "h" else "zs"
        for t in indices:
            a = _clean(nc, name, nc.ds[name][(int(t), *cut)])
            yield a if zb is None else a - zb
    finally:
        nc.close()


def read_flood(model=".", aoi=None, where=None, min_depth=TRANSPARENT_BELOW, classes=None, aoi_crs=None, start=None, end=None,
               every=1, bathy=None) -> dict:
    """Output times and largest depth of a run, as sfmfd.extract() with ``indices``, ``times`` and ``aoi_mask`` added.
    With a raster ``bathy`` the depth, the grid and the statistics are those of the raster pixels."""
    mp, inp = find_map(str(model))
    params = parse_inp(read_text(inp)) if inp else {}
    try:
        nc = NcFile(mp)
    except ValueError as e:
        sys.exit(str(e))
    try:
        gi = _grid_from_nc(nc, params)
        if bathy and not ("zs" in nc.vars and len(nc.shape("zs")) == 3):
            sys.exit(f"--bathy needs the water level over time (zs) in {mp.name}; set dtmapout in sfincs.inp")
        if "h" in nc.vars and len(nc.shape("h")) == 3:
            source = "h"
        elif "zs" in nc.vars and "zb" in nc.vars and len(nc.shape("zs")) == 3 and len(nc.shape("zb")) == 2:
            source = "zs - zb"
        else:
            sys.exit(f"{mp.name} has no water depth or level over time (h, or zs + zb); set dtmapout in sfincs.inp")
        times = nc_times(nc)
        zb = _clean(nc, "zb", nc.ds["zb"][:]) if "zb" in nc.vars and len(nc.shape("zb")) == 2 else None
        active = None if zb is None else np.isfinite(zb)
    finally:
        nc.close()
    if not times:
        sys.exit(f"{mp.name} has no output times")
    idx = [i for i, t in enumerate(times) if (start is None or t >= start) and (end is None or t <= end)][::every]
    if not idx:
        sys.exit(f"no output between the given times (the run has output from {times[0]:%Y-%m-%d %H:%M} to {times[-1]:%Y-%m-%d %H:%M})")
    notes, sub = [], None
    if bathy:
        everywhere = np.ones((gi["nmax"], gi["mmax"]), bool)
        sub = read_bathy(bathy, gi, _cells(gi, everywhere if active is None else active, aoi, where, aoi_crs))
        m0, m1, n0, n1 = sub["cells"]
        level = np.full((n1 - n0 + 1, m1 - m0 + 1), np.nan, "f4")
        for a in _depths(mp, "zs", idx, sub["cells"]):
            level = np.fmax(level, a)
        peak = level.repeat(sub["ry"], 0).repeat(sub["rx"], 1) - sub["z"]
        if zb is not None:
            zb = zb[n0:n1 + 1, m0:m1 + 1]
            notes = _bathy_notes(sub, zb, level - zb, peak, min_depth)
            active = np.isfinite(zb).repeat(sub["ry"], 0).repeat(sub["rx"], 1) & np.isfinite(sub["z"])
        gi, source = sub["gi"], f"zs - {sub['file']}"
    else:
        peak = np.full((gi["nmax"], gi["mmax"]), np.nan, "f4")
        for d in _depths(mp, source, idx):
            peak = np.fmax(peak, d)
    if active is not None:
        peak = np.where(active, np.nan_to_num(peak, nan=0.0), np.nan)
    depth = [None if v != v else v for v in peak.ravel().tolist()]
    picked = [times[i] for i in idx]
    res = _assemble(mp, inp, {"gi": gi, "depth": depth, "source": source, "frames": 1, "subgrid": bool(params.get("sbgfile")),
                              "period": (picked[0], picked[-1]), "params": params},
                    aoi, where, min_depth, classes, roi_crs=aoi_crs)
    m0, m1, n0, n1 = res["window"]
    mask = np.ones(peak.shape, bool) if res["region"] is None else np.frombuffer(bytes(res["region"]), "u1").reshape(peak.shape) > 0
    res.update(indices=idx, times=picked, aoi_mask=mask[n0:n1 + 1, m0:m1 + 1], bathy=sub, notes=res["notes"] + notes)
    return res


# --------------------------------------------------------------------------- #
# Frames
# --------------------------------------------------------------------------- #
def _pixel_dpi(res, width):
    """Resolution at which a pixel of the depth grid is one pixel of the frame (the map is 0.78 of the width, see _draw)."""
    x0, x1, y0, y1 = _view(res)
    inches = min(width * 0.78 / (x1 - x0), 13.0 / (y1 - y0))              # per map unit
    return math.ceil(1 / (min(res["gi"]["dx"], res["gi"]["dy"]) * inches))


def _frames(res, title, continuous, vmax, obs, width, dpi, basemap, outline=False):
    """RGB array of every frame. Only the depth and the text above the map are drawn again for each."""
    s, first = res["stats"], res["min_depth"]
    src = f"depth = {res['source']}"
    if res["bathy"]:
        src += f" ({g(res['gi']['dx'])} m pixels)"
    elif res["subgrid"] and res["source"] != "h":
        src += " (zb: lowest subgrid level of the cell)"
    crs = f"EPSG:{res['gi']['epsg']}" if res["gi"].get("epsg") else ""
    peak = (f"whole animation: {g(s['flooded_area_km2'])} km² of {g(s['active_area_km2'])} km² flooded (depth >= {g(first)} m), "
            f"max {g(s['max_depth'], 3)} m") if s["max_depth"] is not None else f"never deeper than {g(first)} m"
    if res["roi"]:
        crs = " | ".join(x for x in (crs, f"area of interest: {res['roi']['name']}"
                                     + (f" ({res['roi']['where']})" if res["roi"]["where"] else "")) if x)
    texts = (title or f"{res['name']}: flooding", " ", peak, " | ".join(x for x in (src, crs, Path(res["map"]).name) if x),
             "flood depth (m)")
    fig, ax, im, sub = _draw(res, texts, continuous, vmax, False, obs, width, basemap, first, outline)
    fig.set_dpi(dpi)
    over = sorted([*ax.lines, *ax.texts, *ax.patches, *ax.spines.values()], key=lambda a: a.get_zorder())
    moving = [im, *over, sub]
    for a in moving:
        a.set_animated(True)
    canvas = fig.canvas
    im.set_visible(False)                                        # some matplotlib versions draw animated images too
    canvas.draw()
    im.set_visible(True)
    back = canvas.copy_from_bbox(fig.bbox)
    for t, d in zip(res["times"], _depths(res["map"], res["source"], res["indices"], res["window"], res["bathy"])):
        wet = (d >= first) & res["aoi_mask"]
        grid = np.ma.masked_where(~wet, d)[::-1]              # the figure has the top row first
        im.set_data(grid) if hasattr(im, "set_data") else im.set_array(grid)
        sub.set_text(f"{t:%Y-%m-%d %H:%M}   |   flooded area {wet.sum() * res['cell_area'] / 1e6:.2f} km²")
        canvas.restore_region(back)
        for a in moving:
            fig.draw_artist(a)
        yield np.asarray(canvas.buffer_rgba())[..., :3].copy()
    import matplotlib.pyplot as plt
    plt.close(fig)


def _progress(frames, n):
    step = max(1, n // 10)
    for k, f in enumerate(frames, 1):
        yield f
        if k % step == 0 or k == n:
            print(f"  frame {k} of {n}", flush=True)


def _write_gif(frames, out, fps):
    """One palette for all frames, without dithering: unchanged pixels stay equal, which keeps the file small."""
    from PIL import Image
    images = (Image.fromarray(f) for f in frames)
    first = next(images)
    # the first frame has the basemap and the colour bar, so every colour of the animation
    palette = first.quantize(256, method=Image.Quantize.MAXCOVERAGE)

    def convert(i):
        return i.quantize(palette=palette, dither=Image.Dither.NONE)
    convert(first).save(out, format="GIF", save_all=True, append_images=(convert(i) for i in images),
                        duration=max(20, round(100 / fps) * 10), loop=0, optimize=False)


def _write_mp4(frames, out, fps):
    exe = shutil.which("ffmpeg")
    if not exe:
        sys.exit("an .mp4 needs ffmpeg on the PATH; write a .gif instead")
    listed = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True, errors="replace").stdout.split()
    codec = next((c for c in MP4_CODECS if c in listed), None)
    if not codec:
        sys.exit(f"{exe} has no H.264 or MPEG-4 encoder; write a .gif instead")
    quality = {"libx264": ["-crf", "20"], "mpeg4": ["-q:v", "3"]}.get(codec, ["-b:v", "6M"])
    first = next(frames)
    h, w = first.shape[0] // 2 * 2, first.shape[1] // 2 * 2      # yuv420p needs even sizes
    cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-an", "-c:v", codec, *quality, "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", str(out)]
    with tempfile.TemporaryFile() as log:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log)
        try:
            p.stdin.write(first[:h, :w].tobytes())
            for f in frames:
                p.stdin.write(f[:h, :w].tobytes())
            p.stdin.close()
        except OSError:                                          # ffmpeg stopped: its message follows
            pass
        except BaseException:
            p.kill()
            raise
        if p.wait():
            log.seek(0)
            sys.exit(f"ffmpeg failed: {log.read().decode(errors='replace').strip()}")


def animate(res, out, title=None, fps=10.0, dpi=None, continuous=False, vmax=None, obs=False, width=10.0, basemap=True,
            outline=False) -> Path:
    """Write the animation of read_flood() as .gif or .mp4; ``outline`` draws the AOI polygons.
    ``dpi``: default 100; with a bathymetry up to 200, as far as needed to show each of its pixels."""
    out = Path(out)
    writer = {".gif": _write_gif, ".mp4": _write_mp4}.get(out.suffix.lower())
    if not writer:
        sys.exit("the animation must end in .gif or .mp4")
    if res["bathy"]:
        need = _pixel_dpi(res, width)
        dpi = dpi or min(200, max(100, need))
        if dpi < need:
            print(f"  note: a pixel of the animation is larger than one of the bathymetry; --dpi {need} or a smaller --aoi shows them all")
    dpi = dpi or 100
    writer(_progress(_frames(res, title, continuous, vmax, obs, width, dpi, basemap, outline), len(res["indices"])), out, fps)
    return out


# --------------------------------------------------------------------------- #
def _time(text):
    t = parse_time(text)
    if t is None:
        raise argparse.ArgumentTypeError(f"'{text}' is not a time like 2017-07-29 or \"2017-07-29 12:00\"")
    return t


def _positive(kind):
    def number(text):
        v = kind(text)
        if not v > 0:
            raise ValueError
        return v
    number.__name__ = "positive number"
    return number


def main(argv=None):
    ap = argparse.ArgumentParser(description="Animate the flooding of a SFINCS run (GIF or MP4).")
    ap.add_argument("model", nargs="?", default=".", help="model folder or its sfincs_map.nc (default: current folder)")
    ap.add_argument("-o", "--out", metavar="FILE", help=".gif, or .mp4 (needs ffmpeg); "
                    "default <model>_flood[_subgrid][_aoi].gif in the model folder")
    ap.add_argument("--bathy", metavar="FILE", help="bathymetry / elevation raster (GeoTIFF or other GDAL format, model coordinates and "
                    "datum): show the depth on its pixels (zs - bathymetry), the subgrid resolution, instead of one depth per cell")
    ap.add_argument("--aoi", metavar="FILE", help="show only this area of interest (polygons, .shp or .geojson)")
    ap.add_argument("--aoi-where", metavar="FIELD=VALUE", help="use only the AOI features whose attribute FIELD equals VALUE")
    ap.add_argument("--aoi-crs", metavar="CRS", help="coordinate system of the AOI file, e.g. EPSG:4326 (default: from .prj / GeoJSON)")
    ap.add_argument("--outline", action="store_true", help="draw the outline of the AOI")
    ap.add_argument("--start", type=_time, metavar="TIME", help='first time, e.g. "2017-07-29 12:00"')
    ap.add_argument("--end", type=_time, metavar="TIME", help="last time")
    ap.add_argument("--every", type=_positive(int), default=1, metavar="N", help="use every Nth output time (default 1)")
    ap.add_argument("--fps", type=_positive(float), default=10.0, help="frames per second (default 10)")
    ap.add_argument("--min-depth", type=_positive(float), default=TRANSPARENT_BELOW, metavar="M",
                    help=f"shallower water is transparent and not counted as flooded (default {TRANSPARENT_BELOW} m)")
    ap.add_argument("--classes", metavar="LIST", help=f"depth class edges in m (default {','.join(g(c) for c in DEFAULT_CLASSES)})")
    ap.add_argument("--continuous", action="store_true", help="continuous colour scale instead of classes")
    ap.add_argument("--vmax", type=float, help="with --continuous: top of the colour scale")
    ap.add_argument("--obs", action="store_true", help="draw the observation points of sfincs.obs")
    ap.add_argument("--no-basemap", action="store_true", help="do not draw OpenStreetMap under the depth (needs internet)")
    ap.add_argument("--title", help="title above the map")
    ap.add_argument("--dpi", type=_positive(int), help="resolution (default 100; with --bathy up to 200, to show its pixels)")
    ap.add_argument("--width", type=float, default=10.0, help="width in inches (default 10)")
    ap.add_argument("--open", action="store_true", help="open the animation when done")
    a = ap.parse_args(argv)
    classes = None
    if a.classes:
        try:
            classes = [float(x) for x in a.classes.replace(";", ",").split(",") if x.strip()]
        except ValueError:
            ap.error("--classes must be numbers separated by commas")
    if a.out and Path(a.out).suffix.lower() not in (".gif", ".mp4"):
        ap.error("--out must end in .gif or .mp4")
    if (a.aoi_where or a.aoi_crs or a.outline) and not a.aoi:
        ap.error("--aoi-where, --aoi-crs and --outline need --aoi")

    res = read_flood(a.model, a.aoi, a.aoi_where, a.min_depth, classes, a.aoi_crs, a.start, a.end, a.every, a.bathy)
    print(f"SFINCS flooding: {res['name']}, {len(res['times'])} frames from {res['times'][0]:%Y-%m-%d %H:%M} to {res['times'][-1]:%Y-%m-%d %H:%M}")
    if res["bathy"]:
        b = res["bathy"]
        print(f"  bathymetry: {b['file']}, {b['rx']} x {b['ry']} pixels of {g(b['gi']['dx'])} m per cell")
    for n in res["notes"]:
        print(f"  note: {n}")
    out = Path(a.out) if a.out else Path(res["folder"]) / f"{res['name']}_flood{'_subgrid' if a.bathy else ''}{'_aoi' if a.aoi else ''}.gif"
    animate(res, out, a.title, a.fps, a.dpi, a.continuous, a.vmax, a.obs, a.width, not a.no_basemap, a.outline)
    print(f"Animation written to {out.resolve()} ({out.stat().st_size / 1e6:.1f} MB)")
    if a.open:
        import webbrowser
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
