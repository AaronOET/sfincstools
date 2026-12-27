"""
Interactive viewer of the computational mesh of a SFINCS model (pan, zoom, inspect cells).

  sfincsmsh [MODEL] [--bathy FILE.tif] [-o FILE.html] [--no-open]

  MODEL       model folder or its .inp file (default: the current folder, or the
              only folder below it with a sfincs.inp)
  --bathy     bathymetry / elevation raster to draw under the mesh, at its own resolution
  -o          output file (default: sfincs_mesh.html in the model folder)
  --no-open   do not open the browser

Reads the model input files (sfincs.inp, .ind, .msk, subgrid, .qinf, .obs, .crs, .bnd,
.weir ...) and writes one self-contained HTML page that works offline. The model does not
need to have been run, and no model file is changed.

Weirs and thin dams are shown as the lines of their files and as the cell faces that SFINCS
puts them on, with the crest level and discharge coefficient of every weir face.

Supports regular grids with binary input (indexfile, mskfile) and quadtree grids
(qtrfile, NetCDF), rotated or not.
"""
import argparse, base64, gzip, json, math, os, shlex, sys, webbrowser
from pathlib import Path

import numpy as np

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
import netCDF4  # noqa: E402 - after the HDF5 setting


MAX_PIXELS = 12_000_000      # --bathy: a larger raster is averaged to fewer pixels (size of the page, memory of the browser)


def find_inp(path=None):
    """The .inp file of a model folder or file; without ``path`` look here and one folder down."""
    if path is not None:
        p = Path(path).expanduser().resolve()
        if p.is_dir(): p = p / 'sfincs.inp'
        elif p.suffix.lower() != '.inp': p = p.parent / 'sfincs.inp'
        if not p.is_file(): sys.exit(f'Not found: {p}')
        return p
    here = Path.cwd()
    if (here / 'sfincs.inp').is_file(): return here / 'sfincs.inp'
    found = sorted(here.glob('*/sfincs.inp'))
    if not found: sys.exit(f'No sfincs.inp in {here} or one folder down; give the model folder')
    if len(found) > 1: sys.exit('Several models here, give one of: ' + ', '.join(p.parent.name for p in found))
    return found[0]


def read_inp(path):
    """sfincs.inp as {keyword (lower case): value text}"""
    inp = {}
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        if '=' in line:
            k, v = line.split('=', 1)
            inp[k.strip().lower()] = v.split('#')[0].split('!')[0].strip()
    return inp


def read_points(path):
    """x y ["name"] per line (.obs, .bnd, .src)"""
    out = []
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        if not line.strip() or line.lstrip()[0] in '#!': continue
        try: p = shlex.split(line)
        except ValueError: p = line.replace('"', '').split()
        out.append(dict(name=' '.join(p[2:]) or str(len(out) + 1), xy=[[float(p[0]), float(p[1])]]))
    return out


def read_lines(path):
    """name / nrows ncols / x y ... (.crs, .weir, .thd); the columns after x y are kept as ``par``"""
    L = [l.strip() for l in path.read_text(encoding='utf-8', errors='replace').splitlines() if l.strip()]
    out, i = [], 0
    while i < len(L):
        n = int(L[i + 1].split()[0])
        rows = [[float(v) for v in l.split()] for l in L[i + 2:i + 2 + n]]
        out.append(dict(name=L[i], xy=[r[:2] for r in rows], **(dict(par=[r[2:] for r in rows]) if rows and len(rows[0]) > 2 else {})))
        i += 2 + n
    return out


def cell_faces(grid, level, n, m, links):
    """Centres of the two cells and end points of every face between them; ``links``: (cell, next cell, 0 = u or 1 = v)."""
    a, b, v = links
    co, si = np.cos(np.radians(grid['rot'])), np.sin(np.radians(grid['rot']))

    def world(i, j):
        x, y = i * grid['dx'], j * grid['dy']
        return np.stack([grid['x0'] + x * co - y * si, grid['y0'] + x * si + y * co], -1)
    f = 2. ** level
    centre = world((m + .5) / f, (n + .5) / f)
    own = level[a] >= level[b]                        # the face is a side of the smaller of the two cells
    c = np.where(own, a, b)
    i, j = m[c] + (own & (v == 0)), n[c] + (own & (v == 1))
    return centre[a], centre[b], world(i / f[c], j / f[c]), world((i + (v == 1)) / f[c], (j + (v == 0)) / f[c])


def snap(items, faces, bed=None):
    """The faces that SFINCS puts lines on (sfincs_structures.f90): the line crosses the link between two cell centres.
    Gives every item ``faces`` ([x1, y1, x2, y2, parameters ...]) and ``below``, the number of faces that SFINCS ignores
    because the crest is not above the ``bed`` of the face. Where weirs overlap, the highest is used."""
    pa, pb, q1, q2 = faces
    single = lambda p: np.asarray(p, '<f4').astype(float)              # SFINCS keeps coordinates in single precision
    A, B, mid = single(pa), single(pb), (q1 + q2) / 2

    def side(p, q, r):
        return np.sign((q[..., 1] - p[..., 1]) * (r[..., 0] - q[..., 0]) - (q[..., 0] - p[..., 0]) * (r[..., 1] - q[..., 1]))
    best = {}                                                           # face: (item, parameters)
    for k, it in enumerate(items):
        xy, hit = single(it['xy']), {}
        for s, (p, q) in enumerate(zip(xy, xy[1:])):
            lo, hi = np.minimum(p, q), np.maximum(p, q)
            near = np.flatnonzero(((np.maximum(A, B) >= lo) & (np.minimum(A, B) <= hi)).all(1))
            a, b = A[near], B[near]
            for face in near[(side(p, q, a) != side(p, q, b)) & (side(a, b, p) != side(a, b, q))].tolist(): hit[face] = s
        for face, s in hit.items():
            par = []
            if 'par' in it:
                d1, d2 = np.hypot(*(mid[face] - xy[s])), np.hypot(*(mid[face] - xy[s + 1]))
                w = d1 / (d1 + d2)
                par = [round(float(u * (1 - w) + v * w), 3) for u, v in zip(it['par'][s], it['par'][s + 1])]
            if face not in best or par and par[0] > best[face][1][0]: best[face] = (k, par)
    for it in items: it.update(faces=[], below=0)
    for face, (k, par) in sorted(best.items()):
        if par and bed is not None and not par[0] > bed[face]: items[k]['below'] += 1
        else: items[k]['faces'].append([round(float(v), 6 if abs(q1[face, 0]) <= 360 else 2) for v in (*q1[face], *q2[face])] + par)


def read_model(path):
    """Mesh, cell values and layers of a model (folder or .inp file) for write_html()."""
    path = find_inp(path)
    folder, inp = path.parent, read_inp(path)
    f = lambda k, d=0.: float(inp.get(k, d))

    def file(key):
        v = inp.get(key, '')
        return folder / v if v and v.lower() != 'none' and (folder / v).is_file() else None

    if inp.get('qtrfile', 'none').lower() not in ('', 'none'):
        if not file('qtrfile'): sys.exit(f'{folder}: the quadtree file was not found.')
        with netCDF4.Dataset(file('qtrfile')) as d:
            level, n, m, msk = (np.ma.filled(d[k][:], 0).astype(int) for k in ('level', 'n', 'm', 'mask'))
            level, n, m = level - 1, n - 1, m - 1
            grid = {k: float(d.getncattr(k)) for k in ('x0', 'y0', 'dx', 'dy')}
            grid.update(rot=float(d.rotation), nmax=int(d.nmax), mmax=int(d.mmax), levels=int(d.nr_levels))
            nb = [np.ma.filled(d[k][:], 0).astype(int) - 1 for k in ('mu1', 'mu2', 'nu1', 'nu2')]
    else:
        if inp.get('inputformat', 'bin').lower() != 'bin':
            sys.exit('For regular grids this viewer reads binary input only (inputformat = bin).')
        missing = [k for k in ('mmax', 'nmax', 'dx', 'dy') if not inp.get(k)]
        if missing: sys.exit(f"{path}: no {', '.join(missing)}")
        if not file('indexfile') or not file('mskfile'):
            sys.exit(f'{folder}: the index file or mask file was not found.')
        grid = dict(x0=f('x0'), y0=f('y0'), dx=f('dx'), dy=f('dy'), rot=f('rotation'), nmax=int(inp['nmax']), mmax=int(inp['mmax']), levels=1)
        ind = np.fromfile(file('indexfile'), '<i4')
        ind = ind[1:ind[0] + 1] - 1 if len(ind) else ind                   # first value = number of active cells
        msk = np.fromfile(file('mskfile'), 'i1')
        if not len(ind) or len(ind) != len(msk) or ind.min() < 0 or ind.max() >= grid['mmax'] * grid['nmax']:
            sys.exit('The index and mask files do not match the grid in sfincs.inp.')
        m, n = np.divmod(ind, grid['nmax'])           # cells are numbered along n first
        level = np.zeros(len(ind), int)
        num = np.full((grid['nmax'] + 1, grid['mmax'] + 1), -1); num[n, m] = np.arange(len(ind))
        nb = [num[n, m + 1], num[n + 1, m]]
    keep = msk > 0
    if not keep.any(): sys.exit(f'{folder}: the mask has no active cells.')
    # active cell faces in the order of SFINCS: per cell first those to the right (u), then those above (v)
    nxt = np.stack(nb, 1)
    a, side = np.nonzero((nxt >= 0) & keep[:, None] & keep[nxt])
    links = a, nxt[a, side], (side >= len(nb) // 2).astype(int)
    uv, face_bed = len(a), None
    fields = []

    def add(key, label, unit, values):
        if len(values) != len(msk):
            print(f'  {label}: {len(values)} values for {len(msk)} cells, skipped'); return
        fields.append(dict(key=key, label=label, unit=unit, data=np.round(np.asarray(values, float), 3).astype('<f4')[keep]))

    if file('sbgfile'):
        try:
            with netCDF4.Dataset(file('sbgfile')) as d:
                lo, hi = (np.ma.filled(d[k][:].astype(float), np.nan) for k in ('z_zmin', 'z_zmax'))
                if 'uv_zmin' in d.variables and d['uv_zmin'].shape == (uv,): face_bed = np.ma.filled(d['uv_zmin'][:].astype(float), np.nan)
            add('zmin', 'Lowest bed level in cell', 'm', lo)
            add('zmax', 'Highest bed level in cell', 'm', hi)
            add('relief', 'Bed level range in cell', 'm', hi - lo)
        except (OSError, IndexError, KeyError) as e:
            print(f'  subgrid file not read ({e}): no subgrid bed levels')
    if grid['levels'] == 1:
        if file('depfile'):
            dep = np.fromfile(file('depfile'), '<f4').astype(float)
            add('dep', 'Bed level', 'm', dep)
            if not file('sbgfile') and len(dep) == len(msk):
                face_bed = np.maximum(dep[links[0]], dep[links[1]]) + f('huthresh', .05)
        if file('manningfile'): add('man', 'Manning roughness', 's/m^(1/3)', np.fromfile(file('manningfile'), '<f4'))
        if file('qinffile'): add('qinf', 'Infiltration rate', 'mm/h', np.fromfile(file('qinffile'), '<f4'))
    if file('inffile') and inp.get('inftype', '').lower() == 'c2d':
        with netCDF4.Dataset(file('inffile')) as d: add('qinf', 'Infiltration rate', 'mm/h', np.ma.filled(d['qinf'][:], np.nan))

    layers, faces = [], None
    for key, label, kind, color, reader in (
            ('bndfile', 'Water level boundary points', 'point', '#eb6834', read_points),
            ('srcfile', 'Discharge points', 'point', '#2a78d6', read_points),
            ('crsfile', 'Cross-sections', 'line', '#1baf7a', read_lines),
            ('weirfile', 'Weirs', 'line', '#e34948', read_lines),
            ('thdfile', 'Thin dams', 'line', '#eda100', read_lines),
            ('obsfile', 'Observation points', 'point', '#4a3aa7', read_points)):
        if not file(key): continue
        try: items = reader(file(key))
        except (ValueError, IndexError) as e: print(f'  {inp[key]} not read ({e})'); continue
        if key in ('weirfile', 'thdfile') and items:
            faces = cell_faces(grid, level, n, m, links) if faces is None else faces
            snap(items, faces, face_bed)
        if items: layers.append(dict(key=key, label=label, kind=kind, color=color, items=items))

    grid.update(epsg=inp.get('epsg', ''), geo=inp.get('crsgeo', '0') == '1', cells=int(keep.sum()), uv=uv)
    cells = [a[keep].astype(t) for a, t in ((level, 'u1'), (n, '<i4'), (m, '<i4'), (msk, 'u1'))]
    return dict(name=folder.name, grid=grid, cells=cells, fields=fields, layers=layers)


def read_bathy(path, grid):
    """The part of a raster around the model grid, for ``model['bathy']``: levels as whole steps above ``low`` (65535 = no
    data), first row first, and ``t``: x = t0 col + t1 row + t2, y = t3 col + t4 row + t5, relative to x0, y0 of the grid."""
    path = Path(path).expanduser().resolve()
    if not path.is_file(): sys.exit(f'bathymetry file not found: {path}')
    try:
        # before rasterio, see sfani.read_bathy()
        import xml.parsers.expat  # noqa: F401
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.windows import Window
    except ImportError as e:
        sys.exit(f'--bathy needs rasterio (pip install rasterio): {e}')
    try: ds = rasterio.open(path)
    except rasterio.errors.RasterioIOError as e: sys.exit(f'cannot read the bathymetry {path.name}: {e}')
    with ds:
        crs = ds.crs.to_epsg() if ds.crs else None
        if crs and str(grid.get('epsg') or crs) != str(crs):
            sys.exit(f"{path.name} is in EPSG:{crs}, the model in EPSG:{grid['epsg']}; reproject the bathymetry first")
        co, si = math.cos(math.radians(grid['rot'])), math.sin(math.radians(grid['rot']))
        W, H = grid['mmax'] * grid['dx'], grid['nmax'] * grid['dy']
        pad, inv = .02 * max(W, H), ~ds.transform
        px = []
        for u, v in ((-pad, -pad), (W + pad, -pad), (W + pad, H + pad), (-pad, H + pad)):
            x, y = grid['x0'] + u * co - v * si, grid['y0'] + u * si + v * co
            px.append((inv.a * x + inv.b * y + inv.c, inv.d * x + inv.e * y + inv.f))
        c0, r0 = (max(0, math.floor(min(p[k] for p in px))) for k in (0, 1))
        c1, r1 = (min(n, math.ceil(max(p[k] for p in px))) for k, n in ((0, ds.width), (1, ds.height)))
        if c0 >= c1 or r0 >= r1: sys.exit(f'{path.name} does not overlap the model grid; check its coordinate system')
        shrink = max(1., math.sqrt((c1 - c0) * (r1 - r0) / MAX_PIXELS))
        w, h = max(1, int((c1 - c0) / shrink)), max(1, int((r1 - r0) / shrink))
        a = ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0), out_shape=(h, w), masked=True,
                    resampling=Resampling.average if shrink > 1 else Resampling.nearest)
        t, scale, offset = ds.transform, ds.scales[0], ds.offsets[0]
    z = a.astype('f8').filled(np.nan) * scale + offset
    ok = np.isfinite(z)
    if not ok.any(): sys.exit(f'{path.name} has no data inside the model grid')
    low, high, fx, fy = float(z[ok].min()), float(z[ok].max()), (c1 - c0) / w, (r1 - r0) / h
    step = max(.01, (high - low) / 65000)
    v = np.full(z.shape, 65535, 'u2'); v[ok] = np.round((z[ok] - low) / step)
    return dict(file=path.name, w=w, h=h, low=low, step=step, data=v, res=math.hypot(t.a * fx, t.d * fx), sampled=shrink > 1,
                t=[t.a * fx, t.b * fy, t.a * c0 + t.b * r0 + t.c - grid['x0'], t.d * fx, t.e * fy, t.d * c0 + t.e * r0 + t.f - grid['y0']])


def write_html(model, out):
    """Write the viewer page of read_model() to ``out``; a ``bathy`` of read_bathy() in the model is drawn under the mesh."""
    out = Path(out)
    pack = lambda a: base64.b64encode(gzip.compress(a.tobytes(), 9)).decode()
    data = dict(model, cells=[pack(a) for a in model['cells']], fields=[dict(f, data=pack(f['data'])) for f in model['fields']])
    if model.get('bathy'):                            # differences along the rows compress better than the levels
        v = model['bathy']['data']
        data['bathy'] = dict(model['bathy'], data=pack(np.diff(v, axis=1, prepend=np.zeros((len(v), 1), 'u2')).astype('<u2')))
    js = json.dumps(data, ensure_ascii=False).replace('</', '<\\/')
    out.write_text(PAGE.replace('/*DATA*/null', js, 1), encoding='utf-8')
    return out


PAGE = r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<script>(function(){var t;try{t=localStorage.getItem('sfincstools-theme')}catch(e){}document.documentElement.dataset.theme=t==='dark'?'dark':'light'})()</script>
<title>SFINCS mesh</title>
<style>
:root{--bg:#f6f7f9;--panel:#fff;--ink:#1d2433;--muted:#667085;--line:#e4e7ec;--acc:#1e5aa8;--accs:#e6eef9;--bar:#1e5aa8;--warn:#b42318}
:root[data-theme=dark]{color-scheme:dark;--bg:#0f1318;--panel:#171c23;--ink:#e6e9ef;--muted:#98a2b3;--line:#2a313b;--acc:#8fb4ec;--accs:#18243a;--bar:#173a6b;--warn:#f97066}
*{box-sizing:border-box}
body{margin:0;height:100vh;height:100dvh;display:grid;grid-template:auto 1fr/290px 1fr;font:14px/1.45 system-ui,"Segoe UI",Roboto,"Microsoft JhengHei","Noto Sans TC",sans-serif;color:var(--ink);background:var(--bg)}
header{grid-column:1/-1;background:var(--bar);color:#fff;padding:10px 18px;display:flex;gap:4px 16px;align-items:baseline;flex-wrap:wrap}
h1{margin:0;font-size:18px} header button{margin-left:auto}
header button{font:inherit;font-size:12px;padding:3px 12px;border:1px solid #ffffff8c;border-radius:14px;background:none;color:#fff;cursor:pointer}
aside{overflow:auto;background:var(--panel);border-right:1px solid var(--line);padding:4px 16px 20px}
h2{font-size:13px;color:var(--acc);margin:16px 0 6px}
#stage{position:relative;min-width:0;min-height:0;overflow:hidden}
canvas#c{position:absolute;inset:0;width:100%;height:100%;cursor:crosshair;touch-action:none;outline-offset:-3px}
canvas.drag{cursor:grabbing!important}
input,select,aside button{font:inherit;font-size:13px;color:var(--ink);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:4px 8px}
aside button,.zoom button{cursor:pointer} aside button:hover,.zoom button:hover{background:var(--accs)}
select,#goto{width:100%} .row{display:flex;gap:6px;margin:6px 0;align-items:center} .row>*{min-width:0;flex:1}
label.chk{display:flex;gap:8px;align-items:center;margin:3px 0;cursor:pointer} label.chk input{margin:0;accent-color:var(--acc)}
.sw{width:12px;height:12px;border-radius:3px;flex:none} .sw.point{border-radius:50%} .sw.line{height:3px;width:14px}
.muted{color:var(--muted);font-size:12px} #msg{color:var(--warn);font-size:12px;min-height:1.4em}
#ramp{width:100%;height:12px;border-radius:3px;display:block;margin-top:8px}
table{border-collapse:collapse;width:100%;font-size:13px} td{padding:2px 0;vertical-align:top} td:first-child{color:var(--muted);padding-right:10px} td:last-child{text-align:right;font-variant-numeric:tabular-nums}
.places button{display:block;width:100%;text-align:left;border:0;padding:3px 6px;background:none;color:var(--acc)}
.zoom{position:absolute;right:14px;top:14px;display:grid;box-shadow:0 1px 5px #0003;border-radius:8px;overflow:hidden}
.zoom button{height:36px;min-width:36px;border:0;border-bottom:1px solid var(--line);background:var(--panel);color:var(--ink);font:600 18px/1 system-ui}
.zoom button:last-child{font-size:12px;border:0}
#tip{position:absolute;pointer-events:none;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:6px 10px;font-size:12px;box-shadow:0 2px 8px #0003;white-space:nowrap;display:none}
#tip b{display:block}
#foot{position:absolute;left:14px;bottom:12px;pointer-events:none;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:6px 10px;font-size:12px}
#bar{height:5px;border:1.5px solid var(--ink);border-top:0;margin-top:2px}
@media(max-width:760px){body{grid-template:auto 1fr 40%/1fr} aside{order:3;border:0;border-top:1px solid var(--line)}}
</style></head><body>
<header><h1 id="title"></h1><span id="sub"></span><button id="theme" type="button">Light / dark</button></header>
<aside>
 <h2>Colour cells by</h2><select id="field" aria-label="Colour cells by"></select>
 <div id="maskkey"></div>
 <div id="scale"><canvas id="ramp" width="256" height="1"></canvas>
  <div class="row"><input id="lo" type="number" step="any" aria-label="Lowest colour value"><span class="muted" id="unit" style="text-align:center"></span><input id="hi" type="number" step="any" aria-label="Highest colour value"></div>
  <div class="row"><button id="rview" type="button">Fit to view</button><button id="rfull" type="button">Whole model</button></div>
  <div class="muted">These buttons span the middle 96% of values.</div></div>
 <label class="muted" id="oprow">Opacity of the cells<input id="op" type="range" min="0" max="100" value="100" style="width:100%"></label>
 <div id="bathy"><h2>Bathymetry</h2>
  <label class="chk"><input type="checkbox" id="bon" checked><span id="bname" style="overflow-wrap:anywhere"></span></label>
  <label class="chk"><input type="checkbox" id="bshade" checked>Relief shading</label>
  <canvas id="bramp" width="256" height="1" style="width:100%;height:12px;border-radius:3px;display:block;margin-top:8px"></canvas>
  <div class="row"><input id="blo" type="number" step="any" aria-label="Lowest bathymetry colour value"><span class="muted" style="text-align:center">m</span><input id="bhi" type="number" step="any" aria-label="Highest bathymetry colour value"></div>
  <div class="row"><button id="bview" type="button">Fit to view</button><button id="bfull" type="button">Whole model</button></div></div>
 <h2>Selected cell</h2><div id="sel"></div>
 <h2>Layers</h2>
 <label class="chk"><input type="checkbox" id="mesh" checked>Mesh lines</label>
 <label class="chk"><input type="checkbox" id="outline" checked>Edge of active area</label>
 <label class="chk"><input type="checkbox" id="names" checked>Names</label>
 <label class="chk" id="facesrow" title="The cell faces that SFINCS puts weirs and thin dams on"><input type="checkbox" id="faces" checked>Structures on cell faces</label>
 <div id="layers"></div>
 <h2>Go to</h2>
 <div class="row"><select id="gokind" aria-label="Go to type" style="flex:0 0 112px"><option value="c">Cell m, n</option><option value="x">Point x, y</option></select><input id="goto" aria-label="Go to position" placeholder="380, 275"></div><div id="msg" role="status"></div>
 <div class="places" id="places"></div>
 <h2>Mesh</h2><table id="info"></table>
</aside>
<div id="stage"><canvas id="c" tabindex="0" aria-label="Mesh map. Arrow keys pan, plus and minus zoom, 0 shows the whole mesh."></canvas>
 <div class="zoom"><button id="zi" type="button" aria-label="Zoom in">+</button><button id="zo" type="button" aria-label="Zoom out">−</button><button id="zf" type="button">Fit</button></div>
 <div id="foot"><span id="barl"></span><div id="bar"></div><div id="hint" class="muted"></div></div><div id="tip"></div></div>
<script>
const D=/*DATA*/null;
(async()=>{
const $=i=>document.getElementById(i),G=D.grid,{mmax:M,nmax:N,dx,dy}=G,U=G.geo?'°':'m';
const MASK={1:['Active','#c3c9d3','#4b5563'],2:['Water level boundary','#eb6834','#d95926'],3:['Outflow boundary','#2a78d6','#3987e5'],4:['Wave maker','#eda100','#c98500'],5:['Downstream boundary','#1baf7a','#199e70'],6:['Neumann boundary','#e87ba4','#d55181']};
const BLUE=['#cde2fb','#9ec5f4','#6da7ec','#3987e5','#256abf','#184f95','#0d366b'];
const rgb=h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16));
async function unpack(s){const b=Uint8Array.from(atob(s),c=>c.charCodeAt(0));return new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()}
const [lev,cn,cm,mask]=await Promise.all(D.cells.map(unpack)).then(b=>[new Uint8Array(b[0]),new Int32Array(b[1]),new Int32Array(b[2]),new Uint8Array(b[3])]),K=mask.length;
/* refinement levels: level l has cells of dx/2^l; I = cell number + 1 at each position of that level */
const LV=Array.from({length:G.levels},(_,l)=>{const f=2**l,o={f,M:M*f,N:N*f,I:new Int32Array(M*f*N*f),img:document.createElement('canvas'),n:0};o.img.width=o.M;o.img.height=o.N;o.g=o.img.getContext('2d');return o});
for(let k=0;k<K;k++){const L=LV[lev[k]];L.I[cn[k]*L.M+cm[k]]=k+1;L.n++}
const at=(L,i,j)=>i>=0&&j>=0&&i<L.M&&j<L.N?L.I[j*L.M+i]:0, FF=LV[LV.length-1], cover=new Uint8Array(FF.M*FF.N);
for(let k=0;k<K;k++){const q=FF.f/LV[lev[k]].f;for(let b=0;b<q;b++)cover.fill(1,(cn[k]*q+b)*FF.M+cm[k]*q,(cn[k]*q+b)*FF.M+cm[k]*q+q)}
for(const f of D.fields)f.a=new Float32Array(await unpack(f.data));
/* bathymetry: B.v = levels in steps above B.low, 65535 = no data; B.img = its picture, one image pixel per raster pixel */
const B=D.bathy||null;let blo=0,bhi=1;
if(B){const q=new Uint16Array(await unpack(B.data));for(let r=0,k=0;r<B.h;r++)for(let c=0,a=0;c<B.w;c++,k++)q[k]=a=a+q[k]&65535;B.v=q;B.img=document.createElement('canvas');B.img.width=B.w;B.img.height=B.h}
const act=(i,j)=>i>=0&&j>=0&&i<FF.M&&j<FF.N&&cover[j*FF.M+i]>0, dark=()=>document.documentElement.dataset.theme==='dark';
const css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();

/* geometry: cell units (i,j) <-> model x,y <-> screen. x,y are kept relative to x0,y0 */
const R=G.rot*Math.PI/180,co=Math.cos(R),si=Math.sin(R);
const c2w=(i,j)=>[i*dx*co-j*dy*si,i*dx*si+j*dy*co], w2c=(x,y)=>[(x*co+y*si)/dx,(y*co-x*si)/dy];
const cv=$('c'),g=cv.getContext('2d'); let W=1,H=1,dpr=1,cx=0,cy=0,s=1,fitS=1;
const w2s=(x,y)=>[W/2+(x-cx)*s,H/2-(y-cy)*s], s2w=(X,Y)=>[cx+(X-W/2)/s,cy-(Y-H/2)/s], cellpx=()=>Math.min(dx,dy)*s;
let bb=[1/0,1/0,-1/0,-1/0];
for(let k=0;k<K;k++)for(let c=0,f=LV[lev[k]].f;c<4;c++){const q=[(cm[k]+(c&1))/f,(cn[k]+(c>>1))/f];const p=c2w(...q);bb=[Math.min(bb[0],p[0]),Math.min(bb[1],p[1]),Math.max(bb[2],p[0]),Math.max(bb[3],p[1])]}
const calcFit=()=>fitS=.94*Math.min(W/(bb[2]-bb[0]),H/(bb[3]-bb[1]));
function fit(){cx=(bb[0]+bb[2])/2;cy=(bb[1]+bb[3])/2;s=calcFit();draw()}
function zoom(k,X=W/2,Y=H/2){const[a,b]=s2w(X,Y);s=Math.min(Math.max(s*k,fitS*.4),400*FF.f/Math.min(dx,dy));cx=a-(X-W/2)/s;cy=b+(Y-H/2)/s;draw()}
function goCell(i,j,px=40){[cx,cy]=c2w(i,j);s=px/Math.min(dx,dy);draw()}

/* colours: one image per level, one image pixel per cell */
let F=null,lo=0,hi=1,LUT=[];
function lut(){const st=(dark()?[...BLUE].reverse():BLUE).map(rgb);LUT=Array.from({length:256},(_,k)=>{const t=k/255*(st.length-1),a=Math.min(t|0,st.length-2);return st[a].map((v,q)=>Math.round(v+(st[a+1][q]-v)*(t-a)))});
 const r=$('ramp').getContext('2d'),d=r.createImageData(256,1);LUT.forEach((c,k)=>d.data.set([...c,255],k*4));r.putImageData(d,0,0)}
function colour(k){if($('field').value==='-2')return null;if(!F)return rgb((MASK[mask[k]]||MASK[1])[dark()?2:1]);const v=F.a[k];if(v!==v)return null;return LUT[Math.max(0,Math.min(255,Math.round((v-lo)/((hi-lo)||1)*255)))]}
function paint(){const D=LV.map(L=>L.g.createImageData(L.M,L.N));for(let k=0;k<K;k++){const c=colour(k);if(c){const L=LV[lev[k]],p=(cn[k]*L.M+cm[k])*4,d=D[lev[k]].data;d[p]=c[0];d[p+1]=c[1];d[p+2]=c[2];d[p+3]=255}}LV.forEach((L,l)=>L.g.putImageData(D[l],0,0));draw()}
/* bathymetry: green - yellow - brown - white, apart from the blue of the cells; light from the north-west */
const LAND=['#1f5f5b','#3f8f6b','#8dbb74','#dfd68f','#c79a5b','#8f6040','#f4efe9'].map(rgb),BLUT=Array.from({length:256},(_,k)=>{const t=k/255*(LAND.length-1),a=Math.min(t|0,LAND.length-2);return LAND[a].map((v,q)=>v+(LAND[a+1][q]-v)*(t-a))});
function bpaint(){const c=B.img.getContext('2d'),I=c.createImageData(B.w,B.h),d=I.data,v=B.v,w=B.w,h=B.h,sh=$('bshade').checked,m=B.step/(2*B.res)*(G.geo?1/111000:1)*4,f=255/((bhi-blo)||1);
 for(let r=0,k=0;r<h;r++)for(let x=0;x<w;x++,k++){const z=v[k];if(z===65535)continue;const q=BLUT[Math.max(0,Math.min(255,Math.round((B.low+z*B.step-blo)*f)))];let l=1;
  if(sh){const n=(i,ok)=>ok&&v[i]!==65535?v[i]:z,p=(n(k+1,x<w-1)-n(k-1,x>0))*m,s=(n(k+w,r<h-1)-n(k-w,r>0))*m;l=Math.max(.45,Math.min(1.25,1+.45*(p+s)/Math.sqrt(1+p*p+s*s)))}
  const p=k*4;d[p]=q[0]*l;d[p+1]=q[1]*l;d[p+2]=q[2]*l;d[p+3]=255}
 c.putImageData(I,0,0);draw()}
/* raster pixel at a place of the model (relative to x0, y0) */
function bat(x,y){const t=B.t,e=t[0]*t[4]-t[1]*t[3],X=x-t[2],Y=y-t[5],c=Math.floor((X*t[4]-Y*t[1])/e),r=Math.floor((Y*t[0]-X*t[3])/e);const v=c>=0&&r>=0&&c<B.w&&r<B.h?B.v[r*B.w+c]:65535;return v===65535?NaN:B.low+v*B.step}
/* colour range: the middle 96% of the levels under the active cells, or of what is in view */
function brange(view){const v=[];if(view)for(let Y=0;Y<H;Y+=3)for(let X=0;X<W;X+=3){const z=bat(...s2w(X,Y));if(z===z)v.push(z)}
 if(!view){const e=Math.max(1,K/2e5|0);for(let k=0;k<K;k+=e){const z=bat(...mid(k));if(z===z)v.push(z)}if(!v.length)for(let k=0;k<B.v.length;k+=97)if(B.v[k]!==65535)v.push(B.low+B.v[k]*B.step)}
 if(!v.length)return;const t=Float32Array.from(v).sort();blo=+t[Math.floor((t.length-1)*.02)].toFixed(2);bhi=+t[Math.ceil((t.length-1)*.98)].toFixed(2);if(bhi<=blo)bhi=+(blo+.01).toFixed(2);$('blo').value=blo;$('bhi').value=bhi;bpaint()}
const mid=k=>{const f=LV[lev[k]].f;return c2w((cm[k]+.5)/f,(cn[k]+.5)/f)};
function vis(L){const c=[[0,0],[W,0],[0,H],[W,H]].map(p=>w2c(...s2w(...p))),x=c.map(p=>p[0]),y=c.map(p=>p[1]),f=L.f,k=(v,m)=>Math.max(0,Math.min(m,v));
 return[k(Math.floor(Math.min(...x)*f),L.M),k(Math.floor(Math.min(...y)*f),L.N),k(Math.ceil(Math.max(...x)*f),L.M),k(Math.ceil(Math.max(...y)*f),L.N)]}
function range(view){if(!F)return;const v=[];for(let k=0;k<K;k++){if(view){const p=w2s(...mid(k));if(p[0]<0||p[1]<0||p[0]>W||p[1]>H)continue}const q=F.a[k];if(q===q)v.push(q)}
 if(!v.length)return;const t=Float32Array.from(v).sort();lo=+t[Math.floor((t.length-1)*.02)].toFixed(3);hi=+t[Math.ceil((t.length-1)*.98)].toFixed(3);if(hi<=lo)hi=lo+.001;$('lo').value=lo;$('hi').value=+hi.toFixed(3);paint()}

/* edge of the active area, in units of the finest cells */
const edge=new Path2D();
for(let i=0;i<=FF.M;i++)for(let j=0,a=-1;j<=FF.N;j++){const e=j<FF.N&&act(i-1,j)!==act(i,j);if(e&&a<0)a=j;if(!e&&a>=0){edge.moveTo(i,a);edge.lineTo(i,j);a=-1}}
for(let j=0;j<=FF.N;j++)for(let i=0,a=-1;i<=FF.M;i++){const e=i<FF.M&&act(i,j-1)!==act(i,j);if(e&&a<0)a=i;if(!e&&a>=0){edge.moveTo(a,j);edge.lineTo(i,j);a=-1}}

const on={};let sel=null,raf=0;const draw=()=>{raf=raf||requestAnimationFrame(render)};
const fmt=(v,d=3)=>v!==v?'no data':v.toLocaleString('en-US',{maximumFractionDigits:d,minimumFractionDigits:0});
function render(){raf=0;const px=cellpx(),screen=()=>g.setTransform(dpr,0,0,dpr,0,0),[ox,oy]=w2s(0,0);
 const cells=L=>{const q=dpr*s/L.f;g.setTransform(dx*co*q,-dx*si*q,-dy*si*q,-dy*co*q,dpr*ox,dpr*oy)};
 screen();g.clearRect(0,0,W,H);let lines=true;
 if(B&&$('bon').checked){const q=dpr*s,t=B.t;g.setTransform(q*t[0],-q*t[3],q*t[1],-q*t[4],dpr*(W/2+(t[2]-cx)*s),dpr*(H/2-(t[5]-cy)*s));g.imageSmoothingEnabled=Math.abs(t[0])*q<1&&Math.abs(t[1])*q<1;g.drawImage(B.img,0,0);screen()}
 g.globalAlpha=$('op').value/100;
 for(const L of LV){cells(L);g.imageSmoothingEnabled=px/L.f*dpr<1;g.drawImage(L.img,0,0)}
 g.globalAlpha=1;
 for(const L of LV){const p=px/L.f;if(!L.n)continue;if(p<4){lines=false;continue}if(!$('mesh').checked)continue;const[a,b,c,d]=vis(L);cells(L);g.beginPath();
  for(let i=a;i<=c;i++)for(let j=b,q=-1;j<=d;j++){const e=j<d&&(at(L,i-1,j)||at(L,i,j));if(e&&q<0)q=j;if(!e&&q>=0){g.moveTo(i,q);g.lineTo(i,j);q=-1}}
  for(let j=b;j<=d;j++)for(let i=a,q=-1;i<=c;i++){const e=i<c&&(at(L,i,j-1)||at(L,i,j));if(e&&q<0)q=i;if(!e&&q>=0){g.moveTo(q,j);g.lineTo(i,j);q=-1}}
  g.lineWidth=(p>14?1:.6)/p;g.strokeStyle=dark()?'rgba(255,255,255,.38)':'rgba(29,36,51,.42)';g.stroke()}
 if($('outline').checked){cells(FF);g.lineWidth=(px>6?2:1)/px*FF.f;g.strokeStyle=css('--ink');g.stroke(edge)}
 screen();
 for(const L of LV){const px=cellpx()/L.f;if(px<52)continue;const[a,b,c,d]=vis(L);g.textAlign='center';g.textBaseline='middle';
  for(let j=b;j<d;j++)for(let i=a;i<c;i++){const k=at(L,i,j)-1,q=k>=0&&colour(k);if(!q)continue;const[X,Y]=w2s(...mid(k));g.fillStyle=.3*q[0]+.59*q[1]+.11*q[2]>135?'#111827':'#fff';
   g.font='12px system-ui';if(F)g.fillText(fmt(F.a[k],2),X,Y-(px>=70?8:0));if(!F||px>=70){g.font='10px system-ui';g.fillText((i+1)+', '+(j+1),X,Y+(F?9:0))}}}
 const ink=css('--ink'),halo=css('--panel'),boxes=[];
 const label=(t,X,Y)=>{if(!$('names').checked)return;g.font='600 12px system-ui,"Microsoft JhengHei"';const w=g.measureText(t).width;
  for(const[x,y]of[[X+9,Y-9],[X-9-w,Y-9],[X+9,Y+11],[X-9-w,Y+11]]){const r=[x-2,y-8,x+w+2,y+8];if(boxes.some(o=>r[0]<o[2]&&r[2]>o[0]&&r[1]<o[3]&&r[3]>o[1]))continue;boxes.push(r);g.textAlign='left';g.textBaseline='middle';g.lineWidth=4;g.lineJoin='round';g.strokeStyle=halo;g.strokeText(t,x,y);g.fillStyle=ink;g.fillText(t,x,y);return}};
 const P=p=>w2s(p[0]-G.x0,p[1]-G.y0),todo=[];
 for(const L of D.layers){if(!on[L.key])continue;for(const it of L.items){const p=it.xy.map(P);
  if(L.kind==='line'){const F=it.faces&&$('faces').checked&&px>=3?it.faces:[];
   /* the faces used by SFINCS: a thick line; the line of the file is then thin and dashed */
   for(const[w,q]of F.length?[[9,'#fff'],[6,L.color]]:[]){g.beginPath();for(const f of F){g.moveTo(...P(f));g.lineTo(...P(f.slice(2)))}g.lineWidth=w;g.lineCap='round';g.strokeStyle=q;g.stroke()}
   if(F.length)g.setLineDash([7,6]);
   for(const[w,q]of F.length?[[4,'#fff'],[2,'#1d2433']]:[[6,'#fff'],[3,L.color]]){g.beginPath();p.forEach((t,k)=>k?g.lineTo(...t):g.moveTo(...t));g.lineWidth=w;g.lineCap='round';g.lineJoin='round';g.strokeStyle=q;g.stroke()}g.setLineDash([]);
   const x=p.map(t=>t[0]),y=p.map(t=>t[1]),b=[Math.min(...x),Math.max(...x),Math.min(...y),Math.max(...y)];
   /* a structure too short to see at this zoom gets a diamond */
   if(it.faces&&Math.max(b[1]-b[0],b[3]-b[2])<30){const X=(b[0]+b[1])/2,Y=(b[2]+b[3])/2;g.beginPath();[[0,-9],[9,0],[0,9],[-9,0]].forEach((o,k)=>k?g.lineTo(X+o[0],Y+o[1]):g.moveTo(X+o[0],Y+o[1]));g.closePath();g.fillStyle=L.color;g.fill();g.lineWidth=2;g.strokeStyle='#fff';g.stroke();todo.push([it.name,X,Y])}
   else todo.push([it.name,...p[0]])}
  else{g.beginPath();g.arc(...p[0],5,0,7);g.fillStyle=L.color;g.fill();g.lineWidth=2;g.strokeStyle="#fff";g.stroke();if(L.key!=='bndfile'||px>=4)todo.push([L.key==='bndfile'?'bnd '+it.name:it.name,...p[0]])}}}
 todo.reverse().forEach(t=>{if(t[1]>-150&&t[1]<W+150&&t[2]>-20&&t[2]<H+20)label(...t)});
 if(sel){const f=LV[sel[2]].f,q=[[0,0],[1,0],[1,1],[0,1]].map(o=>w2s(...c2w((sel[0]+o[0])/f,(sel[1]+o[1])/f)));for(const[w,k]of[[5,halo],[2.5,css('--warn')]]){g.beginPath();q.forEach((t,n)=>n?g.lineTo(...t):g.moveTo(...t));g.closePath();g.lineWidth=w;g.strokeStyle=k;g.stroke()}
  if(px/f<8){const[X,Y]=w2s(...c2w((sel[0]+.5)/f,(sel[1]+.5)/f));g.beginPath();g.arc(X,Y,11,0,7);g.lineWidth=2.5;g.stroke()}}
 const t=110/s,p=10**Math.floor(Math.log10(t)),n=[5,2,1].find(v=>v*p<=t)*p;$('bar').style.width=n*s+'px';$('barl').textContent=!G.geo&&n>=1000?n/1000+' km':+n.toPrecision(2)+' '+U;
 $('hint').textContent=$('mesh').checked&&!lines?px>=4?'Zoom in to see the smallest cells':'Zoom in to see the cells':''}

/* inspection */
const lohi=(v,u)=>{const a=Math.min(...v),b=Math.max(...v);return(a===b?fmt(a):fmt(a)+' to '+fmt(b))+u};
/* crest level and coefficient: of the line, or of one face */
const weir=r=>r[0]&&r[0].length?['Crest '+lohi(r.map(v=>v[0]),' m'),...(r[0].length>1?['Cd '+lohi(r.map(v=>v[1]),'')]:[])].join(', '):'';
const about=it=>[it.par?weir(it.par):'',it.faces?`on ${it.faces.length} cell faces`+(it.below?`, ${it.below} ignored (crest below the bed)`:''):''].filter(Boolean).join(', ');
/* a cell is [i, j, level], finest first; a position without an active cell gives the coarsest cell there */
const cellIn=(u,v)=>{if(!(u>=0&&v>=0&&u<M&&v<N))return null;for(let l=LV.length-1;l>=0;l--){const f=LV[l].f,i=Math.floor(u*f),j=Math.floor(v*f);if(at(LV[l],i,j)||!l)return[i,j,l]}},cellAt=(X,Y)=>cellIn(...w2c(...s2w(X,Y))),num=c=>at(LV[c[2]],c[0],c[1])-1;
function rows(i,j,l){const f=LV[l].f,k=num([i,j,l]),[x,y]=c2w((i+.5)/f,(j+.5)/f),d=G.geo?6:1,r=[['Cell m, n',(i+1)+', '+(j+1)],...(LV.length>1?[['Level',`${l+1} (${dx/f} × ${dy/f} ${U})`]]:[]),['Centre x',(x+G.x0).toFixed(d)],['Centre y',(y+G.y0).toFixed(d)],['Mask',k>=0?mask[k]+' '+(MASK[mask[k]]||['Other'])[0]:'0 Inactive']];
 if(k>=0)for(const f of D.fields)r.push([f.label,fmt(f.a[k])+(f.a[k]===f.a[k]?' '+f.unit:'')]);return r}
function table(el,r){el.replaceChildren(...r.map(q=>{const t=document.createElement('tr');q.forEach(v=>{const c=document.createElement('td');c.textContent=v;t.append(c)});return t}))}
function select(c){sel=c;const e=$('sel');e.replaceChildren();if(c){const t=document.createElement('table');table(t,rows(...c));e.append(t)}else{e.className='muted';e.textContent='Click a cell to see its values here.'}e.className=c?'':'muted';draw()}
function near(X,Y){let best=null,bd=10;for(const L of D.layers)if(on[L.key])for(const it of L.items){const p=it.xy.map(q=>w2s(q[0]-G.x0,q[1]-G.y0));for(let k=0;k<Math.max(1,p.length-1);k++){const a=p[k],b=p[k+1]||a,vx=b[0]-a[0],vy=b[1]-a[1],t=Math.max(0,Math.min(1,((X-a[0])*vx+(Y-a[1])*vy)/(vx*vx+vy*vy||1))),d=Math.hypot(X-a[0]-t*vx,Y-a[1]-t*vy);if(d<bd){bd=d;best=[L.label+': '+it.name,about(it)]}}
 if(it.faces&&$('faces').checked&&cellpx()>=3)for(const f of it.faces){const[a,b]=[f,f.slice(2)].map(q=>w2s(q[0]-G.x0,q[1]-G.y0)),vx=b[0]-a[0],vy=b[1]-a[1],t=Math.max(0,Math.min(1,((X-a[0])*vx+(Y-a[1])*vy)/(vx*vx+vy*vy||1))),d=Math.hypot(X-a[0]-t*vx,Y-a[1]-t*vy);if(d<bd){bd=d;best=[L.label+': '+it.name+' (cell face)',weir([f.slice(4)])]}}}return best}
function tip(X,Y){const T=$('tip'),c=cellAt(X,Y),o=near(X,Y),z=B&&$('bon').checked?bat(...s2w(X,Y)):NaN;if(!o&&(!c||num(c)<0)&&z!==z){T.style.display='none';return}
 T.replaceChildren();if(o){const b=document.createElement('b');b.textContent=o[0];T.append(b);if(o[1]){const v=document.createElement('div');v.textContent=o[1];T.append(v)}}
 if(z===z){const u=document.createElement('div');u.textContent='Bathymetry: '+fmt(z,2)+' m';T.append(u)}
 if(c){const k=num(c),v=document.createElement('div');v.textContent='m, n: '+(c[0]+1)+', '+(c[1]+1)+(LV.length>1?' (level '+(c[2]+1)+')':'');T.append(v);if(k>=0){const u=document.createElement('div');u.textContent=F?F.label+': '+fmt(F.a[k])+(F.a[k]===F.a[k]?' '+F.unit:''):(MASK[mask[k]]||['Mask '+mask[k]])[0];T.append(u)}else if(z===z)v.textContent+=', inactive'}
 T.style.display='block';T.style.left=Math.max(4,X+16+T.offsetWidth>W?X-T.offsetWidth-12:X+16)+'px';T.style.top=Math.max(4,Y+16+T.offsetHeight>H?Y-T.offsetHeight-12:Y+16)+'px'}

/* mouse, touch, keyboard */
const pt=new Map();let moved=0;const pos=e=>{const r=cv.getBoundingClientRect();return[e.clientX-r.left,e.clientY-r.top]};
cv.onmousedown=e=>{if(e.button===1)e.preventDefault()};   /* wheel button: no browser autoscroll */
cv.onpointerdown=e=>{if(e.button>1)return;cv.setPointerCapture(e.pointerId);moved=pt.size||e.button===1?99:0;pt.set(e.pointerId,pos(e))};
cv.onpointermove=e=>{const p=pos(e),q=pt.get(e.pointerId);if(!q){tip(...p);return}
 if(pt.size===1){moved+=Math.hypot(p[0]-q[0],p[1]-q[1]);if(moved>=4){cv.classList.add('drag');$('tip').style.display='none';cx-=(p[0]-q[0])/s;cy+=(p[1]-q[1])/s;draw()}pt.set(e.pointerId,p)}
 else if(pt.size===2){const o=[...pt].find(v=>v[0]!==e.pointerId)[1],d0=Math.hypot(q[0]-o[0],q[1]-o[1]),d1=Math.hypot(p[0]-o[0],p[1]-o[1]);cx-=(p[0]-q[0])/2/s;cy+=(p[1]-q[1])/2/s;pt.set(e.pointerId,p);zoom(d1/(d0||1),(p[0]+o[0])/2,(p[1]+o[1])/2)}};
cv.onpointerup=e=>{if(!pt.delete(e.pointerId))return;cv.classList.remove('drag');if(moved<4&&!pt.size)select(cellAt(...pos(e)))};
cv.onpointercancel=e=>{pt.delete(e.pointerId);cv.classList.remove('drag')};cv.onpointerleave=()=>$('tip').style.display='none';
cv.addEventListener('wheel',e=>{e.preventDefault();$('tip').style.display='none';zoom(Math.exp(-Math.max(-300,Math.min(300,e.deltaY*(e.deltaMode?33:1)))*.002),...pos(e))},{passive:false});
cv.onkeydown=e=>{if(e.ctrlKey||e.metaKey||e.altKey)return;const m={ArrowLeft:[-80,0],ArrowRight:[80,0],ArrowUp:[0,80],ArrowDown:[0,-80]}[e.key];if(m){cx+=m[0]/s;cy+=m[1]/s;draw()}else if(e.key==='+'||e.key==='=')zoom(1.5);else if(e.key==='-')zoom(1/1.5);else if(e.key==='0')fit();else return;e.preventDefault()};
$('zi').onclick=()=>zoom(1.6);$('zo').onclick=()=>zoom(1/1.6);$('zf').onclick=fit;

/* panel */
document.title='SFINCS mesh · '+D.name;$('title').textContent=document.title;$('sub').textContent=LV.length>1?`quadtree, cells of ${LV.map(L=>dx/L.f).join(', ')} ${U}`:`${M} × ${N} cells of ${dx} × ${dy} ${U}`;
if(B)$('field').append(new Option('No fill: show the bathymetry','-2'));
$('field').append(new Option('Mask','-1'),...D.fields.map((f,k)=>new Option(f.label,k)));
const cnt={};mask.forEach(v=>{cnt[v]=(cnt[v]||0)+1});
function setField(){const none=$('field').value==='-2';F=D.fields[+$('field').value]||null;$('scale').hidden=!F;$('maskkey').hidden=!!F||none;$('oprow').style.display=B&&!none?'block':'none';if(F){$('unit').textContent=F.unit;range(false)}else{$('maskkey').replaceChildren(...Object.keys(cnt).map(k=>{const r=document.createElement('div'),i=document.createElement('span'),m=MASK[k]||['Mask '+k,...MASK[1].slice(1)];r.className='chk';r.style.cssText='display:flex;gap:8px;align-items:center;margin-top:6px';i.className='sw';i.style.background=m[dark()?2:1];r.append(i,`${m[0]} (${fmt(cnt[k])})`);return r}));paint()}}
$('field').onchange=setField;$('op').oninput=draw;$('bathy').hidden=!B;
if(B){$('bname').textContent=B.file+` (${fmt(B.res,B.res<1?6:1)} ${U})`;$('bon').onchange=draw;$('bshade').onchange=bpaint;$('bview').onclick=()=>brange(true);$('bfull').onclick=()=>brange(false);
 for(const k of['blo','bhi'])$(k).onchange=()=>{const a=parseFloat($('blo').value),b=parseFloat($('bhi').value);if(b>a){blo=a;bhi=b;bpaint()}else{$('blo').value=blo;$('bhi').value=bhi}};
 const r=$('bramp').getContext('2d'),d=r.createImageData(256,1);BLUT.forEach((c,k)=>d.data.set([...c,255],k*4));r.putImageData(d,0,0);brange(false)}
$('rview').onclick=()=>range(true);$('rfull').onclick=()=>range(false);
for(const k of['lo','hi'])$(k).onchange=()=>{const a=parseFloat($('lo').value),b=parseFloat($('hi').value);if(b>a){lo=a;hi=b;paint()}else{$('lo').value=lo;$('hi').value=hi}};
$('facesrow').hidden=!D.layers.some(L=>L.items.some(it=>it.faces));if($('facesrow').hidden)$('facesrow').style.display='none';
for(const k of['mesh','outline','names','faces'])$(k).onchange=draw;
for(const L of D.layers){on[L.key]=true;const l=document.createElement('label'),c=document.createElement('input'),i=document.createElement('span');l.className='chk';c.type='checkbox';c.checked=true;c.onchange=()=>{on[L.key]=c.checked;draw()};i.className='sw '+L.kind;i.style.background=L.color;l.append(c,i,`${L.label} (${L.items.length})`);$('layers').append(l);
 if(L.key!=='bndfile')for(const it of L.items){const b=document.createElement('button'),n=it.xy.length;b.type='button';b.textContent=it.name;b.title=[L.label,about(it)].filter(Boolean).join(': ');b.onclick=()=>{const x=it.xy.map(p=>p[0]),y=it.xy.map(p=>p[1]),x0=Math.min(...x),x1=Math.max(...x),y0=Math.min(...y),y1=Math.max(...y);cx=(x0+x1)/2-G.x0;cy=(y0+y1)/2-G.y0;s=Math.min(40/Math.min(dx,dy),.5*Math.min(W,H)/(Math.max(x1-x0,y1-y0)||1e-9));draw()};$('places').append(b)}}
const hint=()=>{$('goto').placeholder=$('gokind').value==='c'?(LV.length>1?'m, n, level':'380, 275'):'x, y'};$('gokind').onchange=hint;hint();
$('goto').onkeydown=e=>{if(e.key!=='Enter')return;const v=$('goto').value.trim().split(/[\s,;]+/).map(Number);let c=null;const cell=$('gokind').value==='c',L=LV[(cell&&v[2]||1)-1];if((v.length===2||cell&&v.length===3)&&v.every(isFinite)&&L){if(!cell)c=cellIn(...w2c(v[0]-G.x0,v[1]-G.y0));else if(v.every(Number.isInteger)){c=at(L,v[0]-1,v[1]-1)?[v[0]-1,v[1]-1,LV.indexOf(L)]:cellIn((v[0]-.5)/L.f,(v[1]-.5)/L.f)}}
 $('msg').textContent=c?'':$('gokind').value==='c'?`Enter m, n from 1, 1 to ${M}, ${N}`+(LV.length>1?' (level 1), or m, n, level.':'.'):'Enter x, y inside the grid.';if(c){const f=LV[c[2]].f;select(c);goCell((c[0]+.5)/f,(c[1]+.5)/f,40*f)}};
const info=[['Active cells',fmt(G.cells)],['Active cell faces (u, v)',fmt(G.uv)]];if(LV.length>1)LV.forEach(L=>info.push([`Cells of ${dx/L.f} ${U}`,fmt(L.n)]));if(!G.geo)info.push(['Active area',fmt(LV.reduce((t,L)=>t+L.n/L.f**2,0)*dx*dy/1e6)+' km²']);info.push(['Origin x0, y0',G.x0+', '+G.y0],['Rotation',G.rot+'°']);if(G.epsg)info.push(['EPSG',G.epsg]);table($('info'),info);
$('theme').onclick=()=>{const t=dark()?'light':'dark';document.documentElement.dataset.theme=t;try{localStorage.setItem('sfincstools-theme',t)}catch(e){}lut();if(F)paint();else setField()};
let first=true;new ResizeObserver(()=>{const r=$('stage').getBoundingClientRect(),old=fitS;W=r.width;H=r.height;dpr=window.devicePixelRatio||1;cv.width=Math.round(W*dpr);cv.height=Math.round(H*dpr);const was=Math.abs(s/old-1)<1e-6;calcFit();if(first||was){first=false;fit()}else draw()}).observe($('stage'));
lut();$('field').value=B?'-2':D.fields.length?'0':'-1';setField();select(null);
window.viewer={state:()=>({cx,cy,s,sel,lo,hi}),cellToScreen:(m,n,l=1)=>w2s(...c2w((m-.5)/2**(l-1),(n-.5)/2**(l-1)))};
})().catch(e=>{document.getElementById('sub').textContent='The viewer could not start: '+e.message});
</script></body></html>
'''


def main(argv=None):
    ap = argparse.ArgumentParser(description='Interactive viewer of the computational mesh of a SFINCS model (HTML page).')
    ap.add_argument('model', nargs='?', help='model folder or its .inp file (default: current folder, or the only model one folder down)')
    ap.add_argument('-o', '--out', metavar='FILE', help='output file (default: sfincs_mesh.html in the model folder)')
    ap.add_argument('--bathy', metavar='FILE', help='bathymetry / elevation raster (GeoTIFF or other GDAL format, in the coordinates of the '
                    'model) to draw under the mesh, at its own resolution')
    ap.add_argument('--no-open', action='store_true', help='do not open the browser')
    a = ap.parse_args(argv)
    inp = find_inp(a.model)
    print(f'Model: {inp.parent}')
    model = read_model(inp)
    g = model['grid']
    print(f"  {g['mmax']} x {g['nmax']} cells, {g['levels']} level(s), {g['cells']} active cells, {g['uv']} active u/v faces")
    if a.bathy:
        b = model['bathy'] = read_bathy(a.bathy, g)
        print(f"  bathymetry: {b['file']}, {b['w']} x {b['h']} pixels of {b['res']:.4g}"
              + (f' (averaged, to stay below {MAX_PIXELS // 10**6} million pixels)' if b['sampled'] else ''))
    for layer in model['layers']:
        for it in layer['items'] if 'faces' in layer['items'][0] else ():
            crest = [p[4] for p in it['faces'] if len(p) > 4]
            print(f"  {layer['label'].lower()}: {it['name']} on {len(it['faces'])} cell faces"
                  + (f', crest {min(crest):g}' + (f' to {max(crest):g}' if max(crest) > min(crest) else '') + ' m' if crest else '')
                  + (f"; {it['below']} faces ignored by SFINCS (crest not above the bed)" if it['below'] else '')
                  + ('' if it['faces'] else ': it has no effect'))
    out = write_html(model, a.out or inp.parent / 'sfincs_mesh.html').resolve()
    print(f'Viewer: {out} ({out.stat().st_size / 1e6:.1f} MB)')
    if not a.no_open: webbrowser.open(out.as_uri())


if __name__ == '__main__':
    main()
