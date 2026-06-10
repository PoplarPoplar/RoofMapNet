import json
import shutil
import sqlite3
import struct
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image

from .geometry_utils import bbox, close_ring, open_ring, polygon_area


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def find_dom_image(instance_dir: Path) -> Path:
    candidates = [
        instance_dir / "01_footprint_dom_sam/dom/result_0.png",
        instance_dir / "01_footprint/dom/result_0.png",
    ]
    for path in candidates:
        if path.exists():
            return path
    hits = sorted(instance_dir.glob("**/dom/result_0.png"))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"DOM image result_0.png not found under {instance_dir}")


def find_align_json(instance_dir: Path) -> Path:
    candidates = [
        instance_dir / "01_footprint_dom_sam/dom/result_0_dom_align.json",
        instance_dir / "01_footprint/dom/result_0_dom_align.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    hits = sorted(instance_dir.glob("**/dom/result_0_dom_align.json"))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"DOM align json not found under {instance_dir}")


def find_footprint_json(instance_dir: Path) -> Optional[Path]:
    candidates = [
        instance_dir / "01_footprint/footprint.json",
        instance_dir / "01_footprint_dom_sam/footprint.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    hits = sorted(instance_dir.glob("**/footprint.json"))
    return hits[0] if hits else None


def find_footprint_gpkg(instance_dir: Path) -> Optional[Path]:
    candidates = [
        instance_dir / "01_footprint/footprint.gpkg",
        instance_dir / "01_footprint_dom_sam/footprint.gpkg",
        instance_dir / "footprint.gpkg",
    ]
    for path in candidates:
        if path.exists() and path.stat().st_size > 0:
            return path
    hits = [p for p in sorted(instance_dir.glob("**/footprint.gpkg")) if p.stat().st_size > 0]
    return hits[0] if hits else None


def _parse_wkb_polygon(blob: bytes) -> Optional[List[List[float]]]:
    # 支持最常见的 GPKG binary header + Polygon WKB，用作 JSON 不存在时的兜底读取。
    if blob[:2] == b"GP":
        flags = blob[3]
        envelope_code = (flags >> 1) & 0b111
        envelope_sizes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
        offset = 8 + envelope_sizes.get(envelope_code, 0)
        blob = blob[offset:]
    if len(blob) < 9:
        return None
    endian = "<" if blob[0] == 1 else ">"
    geom_type = struct.unpack(endian + "I", blob[1:5])[0] % 1000
    if geom_type != 3:
        return None
    pos = 5
    rings = struct.unpack(endian + "I", blob[pos : pos + 4])[0]
    pos += 4
    if rings < 1:
        return None
    n = struct.unpack(endian + "I", blob[pos : pos + 4])[0]
    pos += 4
    pts = []
    for _ in range(n):
        x, y = struct.unpack(endian + "dd", blob[pos : pos + 16])
        pts.append([float(x), float(y)])
        pos += 16
    return pts


def _read_polygon_from_gpkg(path: Path) -> Optional[List[List[float]]]:
    try:
        con = sqlite3.connect(str(path))
        cur = con.cursor()
        rows = cur.execute("SELECT table_name, column_name FROM gpkg_geometry_columns LIMIT 1").fetchall()
        if not rows:
            return None
        table, geom_col = rows[0]
        blob = cur.execute(f'SELECT "{geom_col}" FROM "{table}" LIMIT 1').fetchone()[0]
        return _parse_wkb_polygon(bytes(blob))
    finally:
        try:
            con.close()
        except Exception:
            pass


def load_base_polygon_world(instance_dir: Path) -> Dict:
    json_path = find_footprint_json(instance_dir)
    if json_path is not None:
        data = read_json(json_path)
        polygon = data.get("polygon_closed_xy") or data.get("polygon")
        if polygon is None and data.get("footprints"):
            polygon = data["footprints"][0].get("polygon_closed_xy") or data["footprints"][0].get("polygon")
        if polygon:
            return {"points_world": open_ring(polygon), "source_path": str(json_path), "source_type": "json"}

    gpkg_path = find_footprint_gpkg(instance_dir)
    if gpkg_path is None:
        raise FileNotFoundError(f"Neither footprint.json nor non-empty footprint.gpkg found under {instance_dir}")
    polygon = _read_polygon_from_gpkg(gpkg_path)
    if not polygon:
        raise RuntimeError(f"Could not parse polygon from {gpkg_path}")
    return {"points_world": open_ring(polygon), "source_path": str(gpkg_path), "source_type": "gpkg"}



def _polygon_from_json(path: Path) -> Optional[List[List[float]]]:
    data = read_json(path)
    polygon = data.get("polygon_closed_xy") or data.get("polygon")
    if polygon is None and data.get("footprints"):
        polygon = data["footprints"][0].get("polygon_closed_xy") or data["footprints"][0].get("polygon")
    return polygon


def load_raw_polygon_world(instance_dir: Path) -> Dict:
    """读取 regularize 前 raw footprint；找不到 raw 时失败，不回退 regularized GPKG。"""
    candidates = [
        (instance_dir / "legacy_dom_sam/01_footprint/footprint_raw.gpkg", "gpkg", False),
        (instance_dir / "legacy_dom_sam/01_footprint/footprint_raw.json", "json", False),
        # 当前 Roofer legacy wrapper 的实际 raw 产物名。
        (instance_dir / "legacy_dom_sam/01_footprint/footprint_dom_raw.gpkg", "gpkg", False),
        (instance_dir / "legacy_dom_sam/01_footprint/footprint_dom_raw.json", "json", False),
        (instance_dir / "legacy_dom_sam/01_footprint/raw_footprint.json", "json", False),
        # 兼容用户指定的最后候选：只作为显式路径，不使用 footprint.gpkg。
        (instance_dir / "legacy_dom_sam/01_footprint/footprint.json", "json", True),
    ]
    checked = []
    for path, kind, maybe_regularized in candidates:
        checked.append(str(path))
        if not path.exists() or (kind == "gpkg" and path.stat().st_size <= 0):
            continue
        polygon = _read_polygon_from_gpkg(path) if kind == "gpkg" else _polygon_from_json(path)
        if polygon:
            return {
                "points_world": open_ring(polygon),
                "source_path": str(path),
                "source_type": kind,
                "base_was_regularized": bool(maybe_regularized),
                "checked_paths": checked,
            }
    raise FileNotFoundError("raw_macro 模式找不到 raw footprint；不会回退 regularized footprint.gpkg。checked=" + ", ".join(checked))


def load_dom(instance_dir: Path):
    path = find_dom_image(instance_dir)
    return path, Image.open(path).convert("RGB")


def load_align(instance_dir: Path):
    return read_json(find_align_json(instance_dir))


def feature_collection(features):
    return {"type": "FeatureCollection", "features": features}


def polygon_feature(points, properties):
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [close_ring(points)]},
        "properties": dict(properties),
    }


def line_feature(points, properties):
    return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [list(points[0]), list(points[1])]}, "properties": dict(properties)}


def write_geojson(path, features):
    write_json(path, feature_collection(features))


def _gpkg_geom_polygon(points) -> bytes:
    pts = close_ring(points)
    endian = "<"
    wkb = bytearray()
    wkb.extend(struct.pack("B", 1))
    wkb.extend(struct.pack(endian + "I", 3))
    wkb.extend(struct.pack(endian + "I", 1))
    wkb.extend(struct.pack(endian + "I", len(pts)))
    for x, y in pts:
        wkb.extend(struct.pack(endian + "dd", float(x), float(y)))
    header = bytearray(b"GP")
    header.extend(struct.pack("B", 0))
    header.extend(struct.pack("B", 1))
    header.extend(struct.pack(endian + "I", 0))
    return bytes(header + wkb)


def _gpkg_geom_polygon_with_srs(points_world, srs_id: int = 0) -> bytes:
    # GPKG geometry binary: magic/version/flags/srs_id/envelope + WKB polygon。
    # 坐标保持 world XY；这里不做 DOM pixel 写出。
    pts = close_ring(points_world)
    minx, miny, maxx, maxy = bbox(pts)
    endian = "<"
    wkb = bytearray()
    wkb.extend(struct.pack("B", 1))
    wkb.extend(struct.pack(endian + "I", 3))
    wkb.extend(struct.pack(endian + "I", 1))
    wkb.extend(struct.pack(endian + "I", len(pts)))
    for x, y in pts:
        wkb.extend(struct.pack(endian + "dd", float(x), float(y)))

    header = bytearray(b"GP")
    header.extend(struct.pack("B", 0))
    header.extend(struct.pack("B", 0b00000011))  # little endian + XY envelope
    header.extend(struct.pack(endian + "i", int(srs_id)))
    header.extend(struct.pack(endian + "dddd", float(minx), float(maxx), float(miny), float(maxy)))
    return bytes(header + wkb)


def _quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def get_gpkg_diagnostics(gpkg_path: Path) -> Dict:
    gpkg_path = Path(gpkg_path)
    with sqlite3.connect(str(gpkg_path)) as con:
        cur = con.cursor()
        row = cur.execute("SELECT table_name, column_name, srs_id FROM gpkg_geometry_columns LIMIT 1").fetchone()
        if row is None:
            raise RuntimeError(f"No gpkg_geometry_columns row found in {gpkg_path}")
        table_name, geom_col, srs_id = row
        fields = cur.execute(f"PRAGMA table_info({_quote_ident(table_name)})").fetchall()
        crs = cur.execute(
            "SELECT srs_name, organization, organization_coordsys_id, definition FROM gpkg_spatial_ref_sys WHERE srs_id = ?",
            (srs_id,),
        ).fetchone()
        contents = cur.execute(
            "SELECT min_x, min_y, max_x, max_y, srs_id FROM gpkg_contents WHERE table_name = ?",
            (table_name,),
        ).fetchone()
    return {
        "path": str(gpkg_path),
        "layer_name": table_name,
        "geometry_column": geom_col,
        "srs_id": int(srs_id),
        "crs": None
        if crs is None
        else {
            "srs_name": crs[0],
            "organization": crs[1],
            "organization_coordsys_id": crs[2],
            "definition": crs[3],
        },
        "fields": [{"cid": f[0], "name": f[1], "type": f[2], "notnull": f[3], "default": f[4], "pk": f[5]} for f in fields],
        "contents_bounds": None if contents is None else [contents[0], contents[1], contents[2], contents[3]],
        "contents_srs_id": None if contents is None else contents[4],
    }


def write_refined_gpkg_by_cloning_legacy(legacy_gpkg_path, refined_polygon_world, output_gpkg_path):
    """Copy legacy GPKG and replace only the first feature geometry with refined world XY polygon."""
    legacy_gpkg_path = Path(legacy_gpkg_path)
    output_gpkg_path = Path(output_gpkg_path)
    if not legacy_gpkg_path.exists() or legacy_gpkg_path.stat().st_size == 0:
        raise FileNotFoundError(f"Legacy GPKG not found or empty: {legacy_gpkg_path}")

    output_gpkg_path.parent.mkdir(parents=True, exist_ok=True)
    if output_gpkg_path.exists():
        output_gpkg_path.unlink()
    shutil.copyfile(legacy_gpkg_path, output_gpkg_path)

    with sqlite3.connect(str(output_gpkg_path)) as con:
        cur = con.cursor()
        table_name, geom_col, srs_id = cur.execute(
            "SELECT table_name, column_name, srs_id FROM gpkg_geometry_columns LIMIT 1"
        ).fetchone()
        q_table = _quote_ident(table_name)
        q_geom = _quote_ident(geom_col)
        pk_rows = cur.execute(f"PRAGMA table_info({q_table})").fetchall()
        pk_cols = [row[1] for row in pk_rows if row[5]]
        fid_col = pk_cols[0] if pk_cols else "fid"
        q_fid = _quote_ident(fid_col)
        fid = cur.execute(f"SELECT {q_fid} FROM {q_table} ORDER BY {q_fid} LIMIT 1").fetchone()
        if fid is None:
            raise RuntimeError(f"No feature found in legacy layer {table_name}")
        fid = fid[0]

        triggers = cur.execute("SELECT name, sql FROM sqlite_master WHERE type='trigger' AND sql IS NOT NULL").fetchall()
        for name, _ in triggers:
            cur.execute(f"DROP TRIGGER IF EXISTS {_quote_ident(name)}")

        geom_blob = _gpkg_geom_polygon_with_srs(refined_polygon_world, int(srs_id))
        cur.execute(f"UPDATE {q_table} SET {q_geom} = ? WHERE {q_fid} = ?", (geom_blob, fid))

        minx, miny, maxx, maxy = bbox(refined_polygon_world)
        cur.execute(
            "UPDATE gpkg_contents SET min_x = ?, min_y = ?, max_x = ?, max_y = ? WHERE table_name = ?",
            (float(minx), float(miny), float(maxx), float(maxy), table_name),
        )
        rtree = f"rtree_{table_name}_{geom_col}"
        rtree_exists = cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name = ?", (rtree,)).fetchone()
        if rtree_exists is not None:
            cur.execute(f"DELETE FROM {_quote_ident(rtree)} WHERE id = ?", (fid,))
            cur.execute(
                f"INSERT OR REPLACE INTO {_quote_ident(rtree)}(id, minx, maxx, miny, maxy) VALUES (?, ?, ?, ?, ?)",
                (fid, float(minx), float(maxx), float(miny), float(maxy)),
            )

        for _, sql in triggers:
            cur.execute(sql)
        con.commit()

    legacy_info = get_gpkg_diagnostics(legacy_gpkg_path)
    output_info = get_gpkg_diagnostics(output_gpkg_path)
    return {
        "output_gpkg_cloned_from_legacy": True,
        "legacy_gpkg_path": str(legacy_gpkg_path),
        "legacy_layer_name": legacy_info["layer_name"],
        "output_layer_name": output_info["layer_name"],
        "legacy_crs": legacy_info["crs"],
        "output_crs": output_info["crs"],
        "legacy_fields": legacy_info["fields"],
        "output_fields": output_info["fields"],
        "legacy_geometry_column": legacy_info["geometry_column"],
        "output_geometry_column": output_info["geometry_column"],
        "legacy_srs_id": legacy_info["srs_id"],
        "output_srs_id": output_info["srs_id"],
    }


def write_polygon_gpkg(path, points_world, properties=None, table_name="footprint"):
    # 生成一个最小可读的 GPKG。坐标保持 legacy footprint 的世界 XY，用于 Roofer 输入。
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    minx = min(p[0] for p in points_world)
    maxx = max(p[0] for p in points_world)
    miny = min(p[1] for p in points_world)
    maxy = max(p[1] for p in points_world)
    props = properties or {}
    with sqlite3.connect(str(path)) as con:
        con.executescript(
            f"""
            PRAGMA application_id = 1196444487;
            PRAGMA user_version = 10200;
            CREATE TABLE gpkg_spatial_ref_sys (
              srs_name TEXT NOT NULL, srs_id INTEGER NOT NULL PRIMARY KEY,
              organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL,
              definition TEXT NOT NULL, description TEXT
            );
            INSERT INTO gpkg_spatial_ref_sys VALUES
              ('Undefined Cartesian SRS', -1, 'NONE', -1, 'undefined', 'undefined cartesian coordinate reference system'),
              ('Undefined geographic SRS', 0, 'NONE', 0, 'undefined', 'undefined geographic coordinate reference system');
            CREATE TABLE gpkg_contents (
              table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL, identifier TEXT UNIQUE,
              description TEXT DEFAULT '', last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
              min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER
            );
            CREATE TABLE gpkg_geometry_columns (
              table_name TEXT NOT NULL, column_name TEXT NOT NULL, geometry_type_name TEXT NOT NULL,
              srs_id INTEGER NOT NULL, z TINYINT NOT NULL, m TINYINT NOT NULL,
              PRIMARY KEY (table_name, column_name)
            );
            CREATE TABLE "{table_name}" (
              fid INTEGER PRIMARY KEY AUTOINCREMENT,
              geom BLOB NOT NULL,
              instance_id TEXT,
              source TEXT,
              area DOUBLE
            );
            """
        )
        con.execute(
            "INSERT INTO gpkg_contents(table_name, data_type, identifier, min_x, min_y, max_x, max_y, srs_id) VALUES (?, 'features', ?, ?, ?, ?, ?, -1)",
            (table_name, table_name, minx, miny, maxx, maxy),
        )
        con.execute("INSERT INTO gpkg_geometry_columns VALUES (?, 'geom', 'POLYGON', -1, 0, 0)", (table_name,))
        con.execute(
            f'INSERT INTO "{table_name}"(geom, instance_id, source, area) VALUES (?, ?, ?, ?)',
            (_gpkg_geom_polygon(points_world), props.get("instance_id"), props.get("source"), polygon_area(points_world)),
        )


def write_polygon_json(path, points_world, properties):
    data = {
        "schema": "roofline_mask_refine_v1",
        "polygon_closed_xy": close_ring(points_world),
        "polygon": open_ring(points_world),
        "area_xy": polygon_area(points_world),
        **dict(properties),
    }
    write_json(path, data)
