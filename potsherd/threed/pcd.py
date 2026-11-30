"""Read and write ``.pcd`` point-cloud files (the Point Cloud Library format).

No extra package is needed. All three storage kinds are supported:
``ascii``, ``binary`` and ``binary_compressed``. The fields the app uses
are ``x y z`` (required), colour (``rgb`` or ``rgba``, packed the PCL way,
or separate ``r g b``) and ``normal_x normal_y normal_z``. Other fields are
read and ignored. Points with a missing coordinate (NaN) are dropped.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

_TYPES = {("F", 4): np.float32, ("F", 8): np.float64,
          ("U", 1): np.uint8, ("U", 2): np.uint16, ("U", 4): np.uint32, ("U", 8): np.uint64,
          ("I", 1): np.int8, ("I", 2): np.int16, ("I", 4): np.int32, ("I", 8): np.int64}


@dataclass
class PointCloud:
    points: np.ndarray                 # (N, 3) float64
    colors: np.ndarray | None = None   # (N, 3) uint8, or None
    normals: np.ndarray | None = None  # (N, 3) float64, or None


def _lzf_decompress(data: bytes, out_len: int) -> bytes:
    """LZF decompression (the scheme PCL uses for ``binary_compressed``)."""
    out = bytearray(out_len)
    i = o = 0
    n = len(data)
    while i < n:
        ctrl = data[i]
        i += 1
        if ctrl < 32:  # literal run of ctrl + 1 bytes
            ln = ctrl + 1
            out[o:o + ln] = data[i:i + ln]
            i += ln
            o += ln
        else:  # back reference
            ln = ctrl >> 5
            ref = o - ((ctrl & 0x1F) << 8) - 1
            if ln == 7:
                ln += data[i]
                i += 1
            ref -= data[i]
            i += 1
            ln += 2
            if ref < 0:
                raise ValueError("corrupt compressed .pcd data")
            if ref + ln <= o:
                out[o:o + ln] = out[ref:ref + ln]
                o += ln
            else:  # overlapping copy, byte by byte
                for _ in range(ln):
                    out[o] = out[ref]
                    o += 1
                    ref += 1
    if o != out_len:
        raise ValueError("compressed .pcd data has the wrong length")
    return bytes(out)


def _header(f) -> tuple[dict, int]:
    head: dict[str, list[str]] = {}
    while True:
        line = f.readline()
        if not line:
            raise ValueError("not a .pcd file: header has no DATA line")
        text = line.decode("ascii", "replace").strip()
        if not text or text.startswith("#"):
            continue
        key, *vals = text.split()
        head[key.upper()] = vals
        if key.upper() == "DATA":
            return head, f.tell()


def read_pcd(path: str | Path) -> PointCloud:
    path = Path(path)
    with open(path, "rb") as f:
        head, offset = _header(f)
        raw = f.read()
    fields = head["FIELDS"]
    sizes = [int(s) for s in head.get("SIZE", ["4"] * len(fields))]
    types = [t.upper() for t in head.get("TYPE", ["F"] * len(fields))]
    counts = [int(c) for c in head.get("COUNT", ["1"] * len(fields))]
    n = int(head["POINTS"][0]) if "POINTS" in head else \
        int(head["WIDTH"][0]) * int(head.get("HEIGHT", ["1"])[0])
    kind = head["DATA"][0].lower()

    names = []
    for name, c in zip(fields, counts):
        names += [name] if c == 1 else [f"{name}__{j}" for j in range(c)]
    dtypes = []
    for s, t, c in zip(sizes, types, counts):
        dtypes += [_TYPES[(t, s)]] * c
    if len(set(names)) != len(names):  # e.g. several "_" padding fields
        names = [f"{nm}__dup{j}" for j, nm in enumerate(names)]

    cols: dict[str, np.ndarray] = {}
    if kind == "ascii":
        text = raw.decode("ascii", "replace").split()
        vals = np.array(text[:n * len(names)], dtype=object).reshape(n, len(names))
        for j, (nm, dt) in enumerate(zip(names, dtypes)):
            col = vals[:, j].astype(np.float64)
            if np.issubdtype(dt, np.integer):
                col = col.astype(np.int64).astype(dt)
            elif nm.split("__")[0] in ("rgb", "rgba") and dt == np.float32:
                col = col.astype(np.float32)
            cols[nm] = col
    elif kind == "binary":
        rec = np.dtype([(nm, dt) for nm, dt in zip(names, dtypes)])
        arr = np.frombuffer(raw[:rec.itemsize * n], dtype=rec, count=n)
        cols = {nm: arr[nm] for nm in names}
    elif kind == "binary_compressed":
        comp, uncomp = np.frombuffer(raw[:8], dtype=np.uint32)
        buf = _lzf_decompress(raw[8:8 + int(comp)], int(uncomp))
        pos = 0
        for nm, dt in zip(names, dtypes):  # stored field by field
            size = np.dtype(dt).itemsize * n
            cols[nm] = np.frombuffer(buf[pos:pos + size], dtype=dt)
            pos += size
    else:
        raise ValueError(f"unknown .pcd DATA kind: {kind}")

    for need in ("x", "y", "z"):
        if need not in cols:
            raise ValueError(f"{path.name}: the file has no '{need}' field")
    pts = np.stack([cols["x"], cols["y"], cols["z"]], 1).astype(np.float64)

    colors = None
    for key in ("rgb", "rgba"):
        if key in cols:
            c = cols[key]
            v = np.ascontiguousarray(c).view(np.uint32) if c.dtype.itemsize == 4 else c.astype(np.uint32)
            colors = np.stack([(v >> 16) & 255, (v >> 8) & 255, v & 255], 1).astype(np.uint8)
            break
    if colors is None and all(k in cols for k in ("r", "g", "b")):
        rgb = np.stack([cols["r"], cols["g"], cols["b"]], 1).astype(np.float64)
        if rgb.max() <= 1.0:
            rgb = rgb * 255
        colors = np.clip(rgb, 0, 255).astype(np.uint8)

    normals = None
    if all(k in cols for k in ("normal_x", "normal_y", "normal_z")):
        normals = np.stack([cols["normal_x"], cols["normal_y"], cols["normal_z"]], 1).astype(np.float64)

    keep = np.isfinite(pts).all(1)
    if normals is not None:
        normals = normals[keep]
        if not np.isfinite(normals).all() or np.abs(normals).sum() == 0:
            normals = None
    return PointCloud(pts[keep], None if colors is None else colors[keep], normals)


def write_pcd(path: str | Path, points: np.ndarray, colors: np.ndarray | None = None,
              normals: np.ndarray | None = None, binary: bool = True) -> None:
    """Save points (and optional colours, normals) as a PCL-compatible .pcd."""
    pts = np.asarray(points, np.float32)
    n = len(pts)
    fields = [("x", pts[:, 0]), ("y", pts[:, 1]), ("z", pts[:, 2])]
    if normals is not None:
        nr = np.asarray(normals, np.float32)
        fields += [("normal_x", nr[:, 0]), ("normal_y", nr[:, 1]), ("normal_z", nr[:, 2])]
    if colors is not None:
        c = np.asarray(colors, np.uint32)
        packed = ((c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]).astype(np.uint32)
        fields.append(("rgb", packed.view(np.float32)))
    names = [f for f, _ in fields]
    header = ("# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
              f"FIELDS {' '.join(names)}\nSIZE {' '.join('4' for _ in names)}\n"
              f"TYPE {' '.join('F' for _ in names)}\nCOUNT {' '.join('1' for _ in names)}\n"
              f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\n"
              f"DATA {'binary' if binary else 'ascii'}\n")
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        if binary:
            rec = np.empty(n, dtype=[(nm, np.float32) for nm in names])
            for nm, col in fields:
                rec[nm] = col
            f.write(rec.tobytes())
        else:
            lines = []
            for i in range(n):
                vals = []
                for nm, col in fields:
                    if nm == "rgb":
                        vals.append(repr(float(col[i])))  # exact float32 round-trip
                    else:
                        vals.append(f"{col[i]:.6g}")
                lines.append(" ".join(vals))
            f.write(("\n".join(lines) + "\n").encode("ascii"))
