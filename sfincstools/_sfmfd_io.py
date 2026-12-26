"""File readers and small drawing helpers used by sfmfd."""
from __future__ import annotations

import base64
import datetime as dt
import math
import re
import struct
import zlib
from pathlib import Path

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
       "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]


def g(v, nd=4):
    """Compact number text: integers without decimals, others with ``nd`` significant digits."""
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    try:
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return ""
        if float(v).is_integer() and abs(v) < 1e12:
            return str(int(v))
        return f"{v:.{nd}g}"
    except (TypeError, ValueError):
        return str(v)


def read_text(path: Path) -> str:
    data = Path(path).read_bytes()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


SHP_KIND = {1: "point", 11: "point", 21: "point", 8: "point", 18: "point", 28: "point",
            3: "line", 13: "line", 23: "line", 5: "polygon", 15: "polygon", 25: "polygon"}


def shp_kind(path: Path) -> str | None:
    """'point', 'line' or 'polygon' from the shapefile header."""
    with open(path, "rb") as f:
        hdr = f.read(36)
    return SHP_KIND.get(struct.unpack("<i", hdr[32:36])[0]) if len(hdr) == 36 else None


def read_shp(path: Path, max_shapes=20000) -> list[list[list[tuple[float, float]]]]:
    """Return a list of shapes; each shape is a list of parts; each part a list of (x, y)."""
    out = []
    with open(path, "rb") as f:
        hdr = f.read(100)
        if len(hdr) < 100 or struct.unpack(">i", hdr[:4])[0] != 9994:
            raise ValueError("not a shapefile")
        while len(out) < max_shapes:
            rh = f.read(8)
            if len(rh) < 8:
                break
            _, clen = struct.unpack(">2i", rh)
            rec = f.read(clen * 2)
            if len(rec) < 4:
                break
            st = struct.unpack("<i", rec[:4])[0]
            if st in (1, 11, 21):
                x, y = struct.unpack("<2d", rec[4:20])
                out.append([[(x, y)]])
            elif st in (3, 5, 13, 15, 23, 25):
                nparts, npts = struct.unpack("<2i", rec[36:44])
                parts = list(struct.unpack(f"<{nparts}i", rec[44:44 + 4 * nparts])) + [npts]
                base = 44 + 4 * nparts
                xy = struct.unpack(f"<{2 * npts}d", rec[base:base + 16 * npts])
                pts = list(zip(xy[0::2], xy[1::2]))
                out.append([pts[parts[i]:parts[i + 1]] for i in range(nparts)])
            elif st == 8 or st in (18, 28):
                npts = struct.unpack("<i", rec[36:40])[0]
                xy = struct.unpack(f"<{2 * npts}d", rec[40:40 + 16 * npts])
                out.append([[p] for p in zip(xy[0::2], xy[1::2])])
    return out


def parse_inp(text: str) -> dict:
    """sfincs.inp: one 'key = value' per line (keys lower-cased; values as text)."""
    out = {}
    for line in text.splitlines():
        if "=" not in line or line.lstrip().startswith(("#", "!", "%")):
            continue
        k, v = line.split("=", 1)
        k = k.strip().lower()
        if k:
            out[k] = v.strip()
    return out


def parse_time(s) -> dt.datetime | None:
    if not s:
        return None
    t = re.sub(r"[^0-9]", "", str(s))
    for fmt, n in (("%Y%m%d%H%M%S", 14), ("%Y%m%d%H%M", 12), ("%Y%m%d", 8)):
        if len(t) >= n:
            try:
                return dt.datetime.strptime(t[:n], fmt)
            except ValueError:
                pass
    return None


def read_xy(path: Path) -> list[dict]:
    """Point files (bnd, obs, src): 'x y [name]' per line, the name optionally quoted."""
    out = []
    for line in read_text(path).splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "!", "*")):
            continue
        m = re.match(r"\s*([-+0-9.eE]+)[\s,]+([-+0-9.eE]+)\s*(.*)$", line)
        if not m:
            continue
        try:
            x, y = float(m.group(1)), float(m.group(2))
        except ValueError:
            continue
        name = m.group(3).strip().strip("'\"").strip()
        out.append({"x": x, "y": y, "name": name or f"{len(out) + 1}"})
    return out


def nc_times(nc, var="time") -> list[dt.datetime] | None:
    if var not in nc.vars:
        return None
    units = str(nc.att(var, "units", "") or "")
    m = re.match(r"\s*(\w+)\s+since\s+(\d{4})-(\d{1,2})-(\d{1,2})(?:[ T](\d{1,2}):(\d{1,2})(?::(\d{1,2}(?:\.\d*)?))?)?", units)
    if not m:
        return None
    mult = {"seconds": 1, "second": 1, "s": 1, "minutes": 60, "minute": 60, "min": 60, "hours": 3600, "hour": 3600, "h": 3600,
            "days": 86400, "day": 86400, "d": 86400}.get(m.group(1).lower())
    if mult is None:
        return None
    base = dt.datetime(int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5) or 0), int(m.group(6) or 0),
                       int(float(m.group(7) or 0)))
    try:
        return [base + dt.timedelta(seconds=float(v) * mult) for v in nc.read(var)]
    except (OverflowError, ValueError):
        return None


def png_base64(w, h, raw: bytes) -> str:
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode()


class NcFile:
    """Read-only view of a NetCDF file: variables as flat lists, fill values left in place."""

    def __init__(self, path: Path):
        try:
            import netCDF4
        except ImportError:
            raise ValueError(f"netCDF4 is needed to read {path.name}")
        try:
            self.ds = netCDF4.Dataset(str(path))
        except OSError as e:
            raise ValueError(f"cannot read {path.name}: {e}")
        self.ds.set_auto_mask(False)
        self.vars = {k: {"attrs": {a: v.getncattr(a) for a in v.ncattrs()}} for k, v in self.ds.variables.items()}

    def close(self):
        self.ds.close()

    def dim(self, name):
        return len(self.ds.dimensions[name]) if name in self.ds.dimensions else None

    def shape(self, name):
        return list(self.ds.variables[name].shape)

    def read(self, name):
        return self.ds.variables[name][:].ravel().tolist()

    def att(self, var, key, default=None):
        return self.vars.get(var, {}).get("attrs", {}).get(key, default)
