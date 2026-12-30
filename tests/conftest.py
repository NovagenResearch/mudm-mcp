"""Shared offline fixtures: a small local catalog (`site`) shaped like the live one.

Datasets:
  demo2d  Xenium-like 2D. Vertices in PIXELS (scale 0.2125 um/px). Layers cells + nuclei, zooms 0..1.
          zoom 0 holds each of the 4 cells exactly once (as live: the coarsest zoom has every feature);
          zoom 1 holds cell 3 split across two tiles (5 rows, 4 ids). Long-layout gene facet.
  demo3d  EM-connectome-like 3D (nanometres). The agent descriptor LACKS the features asset; the viewer
          descriptor (tiles/demo3d/tilejson.json) has it with relative hrefs. Wide properties facet.
          Tags carry only body_id; cell_type, pre, post (text) live only in the facet. Two leaves per
          level; at zoom 1 neuron 1 is split over two tiles and neurons 2..5 have 6 vertices.
  anatomy3d  3D reference anatomy (metres), two organs tagged {"organ": ...}; no link key.
  sparse3d  3D, no attribute table, feature_count 3. Zoom 0 holds features 1 and 2; zoom 1 (full resolution)
          holds 1, 2 and 3: the coarse level is incomplete.
  big3d   3D with 60,000 part names (no files) — for response-size tests.
"""
import json
import struct
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

TAGS = pa.map_(pa.string(), pa.string())


def _rect(x0, y0, x1, y1) -> bytes:
    return struct.pack("<8f", x0, y0, x1, y0, x1, y1, x0, y1)


def write_2d_leaf(path: Path, rows: list[tuple]) -> None:
    """rows: (tile_x, tile_y, feature_id, positions_bytes, n_vertices, tags_dict). Polygons, live 2D schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({
        "tile_x": pa.array([r[0] for r in rows], pa.uint16()),
        "tile_y": pa.array([r[1] for r in rows], pa.uint16()),
        "feature_id": pa.array([r[2] for r in rows], pa.uint32()),
        "geom_type": pa.array([3] * len(rows), pa.uint8()),
        "positions": pa.array([r[3] for r in rows], pa.large_binary()),
        "indices": pa.array([b""] * len(rows), pa.large_binary()),
        "ring_lengths": pa.array([[r[4]] for r in rows], pa.list_(pa.uint32())),
        "tags": pa.array([list(r[5].items()) for r in rows], TAGS),
    }), path)


def write_3d_leaf(path: Path, rows: list[tuple]) -> None:
    """rows: (feature_id, flat [x,y,z]* vertex floats, tags_dict[, (tile_x, tile_y, tile_d)[, triangle indices]]).
    The tile defaults to (0,0,0) and the triangles to one (0,1,2) triangle. Live 3D schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tiles = [r[3] if len(r) > 3 else (0, 0, 0) for r in rows]
    tris = [list(r[4]) if len(r) > 4 else [0, 1, 2] for r in rows]
    pq.write_table(pa.table({
        "tile_x": pa.array([t[0] for t in tiles], pa.uint16()),
        "tile_y": pa.array([t[1] for t in tiles], pa.uint16()),
        "tile_d": pa.array([t[2] for t in tiles], pa.uint16()),
        "feature_id": pa.array([r[0] for r in rows], pa.uint32()),
        "geom_type": pa.array([7] * len(rows), pa.uint8()),
        "positions": pa.array([struct.pack(f"<{len(r[1])}f", *r[1]) for r in rows], pa.large_binary()),
        "indices": pa.array([struct.pack(f"<{len(t)}I", *t) for t in tris], pa.large_binary()),
        "tags": pa.array([list(r[2].items()) for r in rows], TAGS),
    }), path)


def _square(cx, cy, half=5):
    return _rect(cx - half, cy - half, cx + half, cy + half)


CELLS_PX = {1: (100, 100), 2: (200, 100), 3: (1000, 1000), 4: (2000, 2000)}  # centroids, pixels
CELL_TYPE = {1: "A", 2: "A", 3: "B", 4: "B"}
NEURON_TYPES = ["KCg-m", "KCg-m", "KCab-s", "MBON01", "DN1a"]


def _CELL_TAGS(i: int) -> dict:
    return {"cell_id": str(i), "layer_type": "cells"}   # the link key to the expression facet


def build_site(root: Path, base: str | None = None) -> Path:
    """Write the fixture catalog under ``root``. ``base`` is what the hrefs in the descriptors start with:
    ``root`` itself (a directory catalog) unless an ``http://`` origin is given."""
    base = str(root) if base is None else str(base).rstrip("/")
    # ---- demo2d -------------------------------------------------------------------------------
    f2 = root / "tiles2d" / "demo2d" / "features.parquet"
    write_2d_leaf(f2 / "zoom=0" / "cells_part_000.mu.parquet",
                  [(0, 0, i, _square(*CELLS_PX[i]), 4, {"cell_type": CELL_TYPE[i], **_CELL_TAGS(i)}) for i in CELLS_PX])
    z1 = [(tx, ty, i, _square(*CELLS_PX[i]), 4, {"cell_type": CELL_TYPE[i], **_CELL_TAGS(i)})
          for i, (tx, ty) in ((1, (0, 0)), (2, (0, 0)), (4, (1, 1)))]
    z1 += [(0, 0, 3, _rect(995, 995, 1000, 1005), 4, {"cell_type": "B", **_CELL_TAGS(3)}),   # cell 3 split over 2 tiles
           (1, 0, 3, _rect(1000, 995, 1005, 1005), 4, {"cell_type": "B", **_CELL_TAGS(3)})]
    write_2d_leaf(f2 / "zoom=1" / "cells_part_000.mu.parquet", z1)
    write_2d_leaf(f2 / "zoom=1" / "nuclei_part_000.mu.parquet",
                  [(0, 0, i, _square(*CELLS_PX[i], half=2), 4, {}) for i in CELLS_PX])
    fac2 = root / "tiles2d" / "demo2d" / "facets" / "expression.parquet"
    fac2.parent.mkdir(parents=True)
    pq.write_table(pa.table({"cell_id": [1, 1, 2, 3, 3, 4],
                             "gene": ["Gad1", "Slc17a7", "Gad1", "Gad1", "Slc17a7", "Slc17a7"],
                             "count": [5, 1, 3, 2, 7, 9]}), fac2)
    parts2 = ["zoom=0/cells_part_000.mu.parquet", "zoom=1/cells_part_000.mu.parquet",
              "zoom=1/nuclei_part_000.mu.parquet"]
    d2 = {
        "tilejson": "3.0.0", "name": "Demo mouse brain", "minzoom": 0, "maxzoom": 1,
        "mudm:kind": "2d", "mudm:platform": "xenium",
        "mudm:coordinate_space": {"space": "image-pixel-XYZ", "units": "micrometre"},
        "mudm:bounds_um": [0, 0, 500, 500],
        "vector_layers": [{"id": "cells", "description": "polygon",
                           "fields": {"tile_x": "integer", "tile_y": "integer", "feature_id": "integer",
                                      "geom_type": "text", "positions": "text", "indices": "text",
                                      "ring_lengths": "text", "tags": "text", "zoom": "integer",
                                      "cell_type": "string", "gene": "vector<int>"},
                           "fieldenums": {"gene": [f"Gene{i}" for i in range(5000)],
                                          "cell_type": ["A", "B"]}}],
        "multiscale": {"axes": [{"name": "x", "type": "space", "unit": "micrometer"},
                                {"name": "y", "type": "space", "unit": "micrometer"}],
                       "coordinateTransformations": [{"type": "scale", "scale": [0.2125, 0.2125]}]},
        "assets": [
            {"role": "raster", "href": f"{base}/tiles2d/demo2d/raster/{{z}}/{{x}}/{{y}}.png",
             "min_zoom": 0, "max_zoom": 1},
            {"role": "features", "href": f"{base}/tiles2d/demo2d/features.parquet/",
             "parts": parts2, "zooms": [0, 1], "full_res_zoom": 1},
            {"role": "facets", "href": f"{base}/tiles2d/demo2d/facets/expression.parquet", "facet": "gene",
             "layout": "long", "key": "cell_id", "columns": ["cell_id", "gene", "count"], "layer": "cells"}]}
    # ---- demo3d (features only in the viewer descriptor) --------------------------------------
    f3 = root / "tiles" / "demo3d" / "features.parquet"
    def v0(i):   # the one-triangle mesh of neuron i: x from 1000*i to 1000*i + 300 nm
        x = 1000 * i
        return [x, 0, 0, x + 300, 0, 0, x, 300, 300]

    def v1(i):   # zoom 1: six vertices, two triangles, same bounding box as v0
        x = 1000 * i
        return v0(i) + [x + 300, 300, 300, x + 150, 150, 150, x + 300, 0, 300]

    def tags3(i):
        return {"body_id": str(1000 + i)}

    z0 = {i: (i, v0(i), tags3(i)) for i in range(1, 6)}
    z1 = {i: (i, v1(i), tags3(i), (0, 0, 0), [0, 1, 2, 3, 4, 5]) for i in range(2, 6)}
    # neuron 1 at zoom 1: split over two tiles, x 1000..1150 and 1150..1300
    z1_n1 = [(1, [1000, 0, 0, 1150, 0, 0, 1000, 300, 300], tags3(1), (0, 0, 0)),
             (1, [1150, 0, 0, 1300, 0, 0, 1150, 300, 300], tags3(1), (1, 0, 0))]
    for zoom, rows in ((0, z0), (1, z1)):
        first = ([rows[1]] if zoom == 0 else z1_n1) + [rows[2], rows[3]]
        write_3d_leaf(f3 / f"zoom={zoom}" / "part_000.mu.parquet", first)
        write_3d_leaf(f3 / f"zoom={zoom}" / "part_001.mu.parquet", [rows[4], rows[5]])
    fac3 = root / "tiles" / "demo3d" / "facets" / "properties.parquet"
    fac3.parent.mkdir(parents=True)
    pq.write_table(pa.table({"id": [f"{NEURON_TYPES[i - 1]} ({1000 + i})" for i in range(1, 6)],
                             "body_id": pa.array([1000 + i for i in range(1, 6)], pa.int64()),
                             "cell_type": NEURON_TYPES,
                             "pre": ["10", "20", "30", "40", "50"],
                             "post": ["1", "2", "3", "4", "n/a"]}), fac3)
    layers3 = [{"id": "default", "description": "mesh",
                "fields": {"cell_type": "string", "brain_regions": "string", "pre": "number", "post": "number"},
                "fieldranges": {"pre": [10, 50], "post": [1, 5]},
                "fieldenums": {"cell_type": ["DN1a", "KCab-s", "KCg-m", "MBON01"]}}]
    facet3 = {"role": "facets", "key": "id", "layout": "wide",
              "columns": ["id", "body_id", "brain_regions", "cell_type", "pre", "post"]}   # brain_regions: advertised, absent
    d3_agent = {"tilejson": "3.0.0", "name": "Demo connectome", "minzoom": 0, "maxzoom": 1,
                "mudm:kind": "3d", "mudm:coordinate_space": {"space": "image-pixel-XYZ", "meters_per_unit": None},
                "vector_layers": layers3,
                "assets": [{"role": "tiles3d", "href": f"{base}/tiles/demo3d/tileset.json"},
                           {**facet3, "href": f"{base}/tiles/demo3d/facets/properties.parquet"}]}
    d3_viewer = {"tilejson": "3.0.0", "minzoom": 0, "maxzoom": 1, "vector_layers": layers3,
                 "assets": [{**facet3, "href": "facets/properties.parquet"},
                            {"role": "features", "href": "features.parquet/",
                             "parts": [f"zoom={z}/part_{k:03d}.mu.parquet" for z in (0, 1) for k in (0, 1)],
                             "zooms": [0, 1], "full_res_zoom": 1}]}
    # ---- anatomy3d (3D reference anatomy, metres; no link key) --------------------------------------
    fa = root / "tiles" / "anatomy3d" / "features.parquet"
    write_3d_leaf(fa / "zoom=0" / "part_000.mu.parquet",
                  [(1, [0, 0, 0, 0.1, 0, 0, 0, 0.1, 0.1], {"organ": "brain"}),
                   (2, [0.2, 0, 0, 0.3, 0, 0, 0.2, 0.1, 0.1], {"organ": "heart"})])
    faca = root / "tiles" / "anatomy3d" / "facets" / "properties.parquet"
    faca.parent.mkdir(parents=True)
    pq.write_table(pa.table({"id": ["Brain_L", "Heart"], "organ": ["brain", "heart"]}), faca)
    layers_a = [{"id": "default", "description": "mesh", "fields": {"organ": "string"},
                 "fieldenums": {"organ": ["brain", "heart"]}}]
    facet_a = {"role": "facets", "key": "id", "layout": "wide", "columns": ["id", "organ"]}
    d_anat = {"tilejson": "3.0.0", "name": "Demo anatomy", "minzoom": 0, "maxzoom": 0, "mudm:kind": "3d",
              "vector_layers": layers_a,
              "assets": [{"role": "tiles3d", "href": f"{base}/tiles/anatomy3d/tileset.json"},
                         {**facet_a, "href": f"{base}/tiles/anatomy3d/facets/properties.parquet"},
                         {"role": "features", "href": f"{base}/tiles/anatomy3d/features.parquet/",
                          "parts": ["zoom=0/part_000.mu.parquet"], "zooms": [0], "full_res_zoom": 0}]}
    # ---- sparse3d (an incomplete coarse level) -------------------------------------------------
    fs = root / "tiles" / "sparse3d" / "features.parquet"
    tri = lambda x: [x, 0, 0, x + 300, 0, 0, x, 300, 300]   # noqa: E731
    write_3d_leaf(fs / "zoom=0" / "part_000.mu.parquet",
                  [(1, tri(1000), {"body_id": "1"}), (2, tri(2000), {"body_id": "2"})])
    write_3d_leaf(fs / "zoom=1" / "part_000.mu.parquet",
                  [(i, tri(1000 * i), {"body_id": str(i)}) for i in (1, 2, 3)])
    d_sparse = {"tilejson": "3.0.0", "name": "Sparse connectome", "minzoom": 0, "maxzoom": 1, "mudm:kind": "3d",
                "vector_layers": [{"id": "default", "description": "mesh", "fields": {}}],
                "assets": [{"role": "tiles3d", "href": f"{base}/tiles/sparse3d/tileset.json"},
                           {"role": "features", "href": f"{base}/tiles/sparse3d/features.parquet/",
                            "parts": [f"zoom={z}/part_000.mu.parquet" for z in (0, 1)],
                            "zooms": [0, 1], "full_res_zoom": 1}]}
    # ---- big3d (names only) -------------------------------------------------------------------
    big_parts = [f"zoom={z}/part_{i:05d}.mu.parquet" for z in range(5) for i in range(12_000)]
    d_big = {"tilejson": "3.0.0", "name": "Big connectome", "minzoom": 0, "maxzoom": 4, "mudm:kind": "3d",
             "vector_layers": [{"id": "default", "description": "mesh", "fields": {"cell_type": "string"},
                                "fieldenums": {"cell_type": [f"type{i}" for i in range(6000)]}}],
             "assets": [{"role": "tiles3d", "href": f"{base}/tiles/big3d/tileset.json"},
                        {"role": "features", "href": f"{base}/tiles/big3d/features.parquet/",
                         "parts": big_parts, "zooms": [0, 1, 2, 3, 4], "full_res_zoom": 4}]}

    for ds, desc in (("demo2d", d2), ("demo3d", d3_agent), ("anatomy3d", d_anat), ("sparse3d", d_sparse),
                     ("big3d", d_big)):
        (root / "datasets" / ds).mkdir(parents=True, exist_ok=True)
        (root / "datasets" / ds / "tilejson.json").write_text(json.dumps(desc))
    (root / "tiles" / "demo3d" / "tilejson.json").write_text(json.dumps(d3_viewer))
    (root / "pyramids.json").write_text(json.dumps({"version": "1.0", "pyramids": [
        {"id": "demo2d", "label": "Demo mouse brain", "kind": "2d", "tilejson": "datasets/demo2d/tilejson.json",
         "features": "tiles2d/demo2d/features.parquet/", "feature_count": 4, "featured": True,
         "summary": "A demo coronal section.", "license": "CC-BY-4.0", "tags": ["transcriptomics"],
         "organism": "Mus musculus", "sex": "Unspecified", "technique": "Xenium", "prep": "FFPE",
         "condition": "n/a", "tissue": "Brain", "citation": "Doe 2024"},
        {"id": "demo3d", "label": "Demo fly connectome", "kind": "3d", "tilejson": "datasets/demo3d/tilejson.json",
         "features": "tiles/demo3d/features.parquet/", "feature_count": 5,
         "organism": "Drosophila melanogaster", "technique": "EM connectomics", "tissue": "Brain / CNS"},
        {"id": "anatomy3d", "label": "Demo anatomy", "kind": "3d", "tilejson": "datasets/anatomy3d/tilejson.json",
         "features": "tiles/anatomy3d/features.parquet/", "feature_count": 2,
         "technique": "3D reference anatomy", "tissue": "Whole body"},
        {"id": "sparse3d", "label": "Sparse connectome", "kind": "3d", "tilejson": "datasets/sparse3d/tilejson.json",
         "features": "tiles/sparse3d/features.parquet/", "feature_count": 3,
         "organism": "Drosophila melanogaster", "technique": "EM connectomics", "tissue": "Brain / CNS"},
        {"id": "big3d", "label": "Big fly connectome", "kind": "3d", "tilejson": "datasets/big3d/tilejson.json",
         "features": "tiles/big3d/features.parquet/", "feature_count": 25000,
         "organism": "Drosophila melanogaster", "technique": "EM connectomics", "tissue": "Brain / CNS"}]}))
    return root


@pytest.fixture
def site(tmp_path) -> Path:
    return build_site(tmp_path / "site")


@pytest.fixture
def stub_httpx_get(monkeypatch):
    """``stub_httpx_get(body)`` replaces ``httpx.get``; returns the list of URLs requested so far."""
    def install(body: bytes, fail: bool = False) -> list[str]:
        import httpx
        calls: list[str] = []

        class _Resp:
            content = body

            def raise_for_status(self):
                return None

        def fake_get(url, **_kw):
            calls.append(url)
            if fail:
                raise httpx.ConnectError("offline")
            return _Resp()

        monkeypatch.setattr(httpx, "get", fake_get)
        return calls
    return install


class _Served:
    """What the HTTP test server has sent: ``bytes_sent`` (body bytes of the GET responses), ``paths`` (the
    path of every request), ``log`` (method, path, body bytes, Range header of each) and ``url`` (the catalog origin)."""

    def __init__(self, url: str):
        import threading
        self.url = url
        self.root: Path | None = None        # the directory served
        self.lowercase_headers = False       # send header names in lowercase
        self.chunked = False                 # send GET bodies chunked, with no Content-Length
        self._lock = threading.Lock()
        self.bytes_sent = 0
        self.paths: list[str] = []
        self.log: list[tuple] = []

    def reset(self) -> None:
        with self._lock:
            self.bytes_sent = 0
            self.paths = []
            self.log = []

    def record(self, path: str, n_bytes: int | None, method: str = "GET", rng: str | None = None) -> None:
        with self._lock:
            self.paths.append(path)
            self.log.append((method, path, n_bytes, rng))
            if n_bytes:
                self.bytes_sent += n_bytes


def _byte_range(header: str | None, size: int) -> tuple[int, int] | None:
    """``(first, last)`` of a single ``bytes=a-b`` / ``a-`` / ``-n`` range, or None when there is none."""
    if not header or not header.startswith("bytes="):
        return None
    first, _, last = header[6:].partition("-")
    if first == "":
        n = int(last)
        return max(0, size - n), size - 1
    return int(first), min(int(last), size - 1) if last else size - 1


@pytest.fixture(scope="session")
def _httpfs_available() -> None:
    import duckdb
    try:
        duckdb.connect().execute("INSTALL httpfs; LOAD httpfs")
    except duckdb.Error as exc:
        pytest.skip(f"DuckDB cannot load httpfs: {str(exc).splitlines()[0]}")


@pytest.fixture
def http_site(tmp_path, _httpfs_available):
    """A freshly built site served from 127.0.0.1 on a free port (HEAD, whole and single-range GET, HTTP/1.1
    keep-alive, concurrent requests, 404 for a missing file); stopped when the test ends. Yields an object with
    ``url``, ``bytes_sent``, ``paths`` and ``reset()``."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import unquote, urlparse

    root = tmp_path / "http_site"
    root.mkdir()
    sockets, sockets_lock = [], threading.Lock()
    served = _Served("")
    served.root = root

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30

        def setup(self):
            super().setup()
            with sockets_lock:
                sockets.append(self.connection)

        def log_message(self, *args):
            pass

        def _file(self) -> Path | None:
            rel = unquote(urlparse(self.path).path).lstrip("/")
            target = (root / rel).resolve()
            if root.resolve() in target.parents and target.is_file():
                return target
            return None

        def _send(self, head_only: bool) -> None:
            target = self._file()
            if target is None:
                body, status, headers = b"", 404, {}
            else:
                data = target.read_bytes()
                rng = _byte_range(self.headers.get("Range"), len(data))
                if rng is None:
                    body, status, headers = data, 200, {}
                else:
                    first, last = rng
                    body, status = data[first:last + 1], 206
                    headers = {"Content-Range": f"bytes {first}-{last}/{len(data)}"}
                if head_only:   # a HEAD answers with the headers of the whole file
                    headers["Content-Length"] = str(len(data))
            self.send_response(status)
            case = str.lower if served.lowercase_headers else (lambda name: name)
            chunked = served.chunked and not head_only
            self.send_header(case("Accept-Ranges"), "bytes")
            self.send_header(case("Content-Type"), "application/octet-stream")
            if target is not None:   # as S3 / CloudFront answer: DuckDB's file cache keys on these
                st = target.stat()
                self.send_header(case("ETag"), f'"{st.st_mtime_ns:x}-{st.st_size:x}"')
                self.send_header(case("Last-Modified"), self.date_time_string(st.st_mtime))
            for k, v in headers.items():
                self.send_header(case(k), v)
            if chunked:
                self.send_header(case("Transfer-Encoding"), "chunked")
            elif "Content-Length" not in headers:
                self.send_header(case("Content-Length"), str(len(body)))
            self.end_headers()
            if chunked:
                if body:
                    self.wfile.write(f"{len(body):x}\r\n".encode() + body + b"\r\n")
                self.wfile.write(b"0\r\n\r\n")
            elif not head_only:
                self.wfile.write(body)
            served.record(urlparse(self.path).path, None if head_only else len(body),
                          "HEAD" if head_only else "GET", self.headers.get("Range"))

        def do_GET(self):
            try:
                self._send(False)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

        def do_HEAD(self):
            try:
                self._send(True)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = False
    served.url = f"http://127.0.0.1:{server.server_address[1]}"
    build_site(root, served.url)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield served
    finally:
        server.shutdown()
        with sockets_lock:
            for sock in sockets:   # idle keep-alive connections would hold their handler threads
                try:
                    sock.shutdown(2)
                except OSError:
                    pass
        server.server_close()   # joins the handler threads
        thread.join(timeout=10)


def give_ontology(root: Path, base: str, **over) -> None:
    """Write a small ontology edition into the catalog under ``root``, with hrefs that start with ``base``.
    ``over`` replaces members of its index. A neuron term CL:1 stands above FBbt:2; ``ties`` is the larger file."""
    folder = root / "ontologies" / "0.1-machine"
    folder.mkdir(parents=True)
    pq.write_table(pa.table({
        "entry": ["demo2d", "demo3d", "demo3d"],
        "file": ["cells.parquet", "properties.parquet", "properties.parquet"],
        "field": ["cell_type"] * 3,
        "subject_label": ["N", "KCg-m", "glia"],
        "object_id": ["CL:1", "FBbt:2", "CL:9"],
    }), folder / "ties.parquet")
    pq.write_table(pa.table({"term": ["FBbt:2"], "ancestor": ["CL:1"], "path": ["is_a"], "link": ["published"]}),
                   folder / "ancestors.parquet")
    tables = {name: {"href": f"{base}/ontologies/0.1-machine/{name}.parquet",
                     "bytes": (folder / f"{name}.parquet").stat().st_size} for name in ("ties", "ancestors")}
    index = {"edition": "0.1-machine", "state": "machine-derived", "rows": 3, "reviewed_rows": 0,
             "note": "No row is never a no.", "readme": f"{base}/ontologies/0.1-machine/README.md", "tables": tables, "editions": []}
    (root / "ontologies" / "index.json").write_text(json.dumps({**index, **over}))
