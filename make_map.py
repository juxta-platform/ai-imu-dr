"""Occupancy grid, metadata, OSM road graph, and road heights for run.py.

    python make_map.py recording.csv --out-dir maps/run --stem occupancy
    python make_map.py maps/run/occupancy.npy

Reads gps_lat / gps_lon, pads the track, and queries OpenStreetMap twice.
The first query strokes free cells into ``<stem>.npy`` and writes
``<stem>_metadata.json``. The second builds ``<stem>_roads.json``: ways split
at every shared node, in metres, x east and y north from the UTM origin.
A DEM is then sampled along each edge and written to ``<stem>_roads_z.json``.

Pass an existing occupancy ``.npy`` to add heights to a map that already has
``*_roads.json``. Pass ``--map <stem>.npy`` and ``--centreline <stem>_roads_z.json``
to run.py. ``--terrain`` needs the height file.
"""
import argparse
import csv
import glob
import json
import math
import os
import ssl
import struct
import time
import urllib.error
import urllib.parse
import urllib.request

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates


CELL_M = 5.0
PAD_M = 250.0
BUFFER_M = 5.0

# Stroke width in cells. A cell is 5 m, and the stroke is centered on the OSM way.
ROAD_WIDTH_CELLS = {
    'motorway': 6, 'motorway_link': 4,
    'trunk': 5, 'trunk_link': 4,
    'primary': 4, 'primary_link': 3,
    'secondary': 3, 'secondary_link': 2,
    'tertiary': 2, 'tertiary_link': 2,
    'unclassified': 2, 'residential': 2, 'living_street': 2, 'service': 2,
}

# Vehicle roads only. Footways, park paths, tracks, cycleways and steps are not traversable.
ROAD_TYPES = (
    'motorway', 'motorway_link', 'trunk', 'trunk_link', 'primary', 'primary_link',
    'secondary', 'secondary_link', 'tertiary', 'tertiary_link', 'unclassified',
    'residential', 'living_street', 'service', 'road',
)

TRACK_COLORS = (
    '#00b0ff', '#ff9100', '#00e676', '#ff1744',
    '#d500f9', '#ffea00', '#ff4081', '#64ffda',
)


def wgs84_to_utm(lat, lon, zone):
    a = 6378137.0
    f = 1 / 298.257223563
    b = a * (1 - f)
    e2 = (a * a - b * b) / (a * a)
    ep2 = e2 / (1 - e2)
    k0 = 0.9996
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    lat = np.radians(np.asarray(lat, dtype=np.float64))
    lon = np.radians(np.asarray(lon, dtype=np.float64))
    n = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    t = np.tan(lat) ** 2
    c = ep2 * np.cos(lat) ** 2
    aa = (lon - lon0) * np.cos(lat)
    m = a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * lat
             - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * np.sin(2 * lat)
             + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * np.sin(4 * lat)
             - (35 * e2 ** 3 / 3072) * np.sin(6 * lat))
    easting = k0 * n * (aa + (1 - t + c) * aa ** 3 / 6
                        + (5 - 18 * t + t * t + 72 * c - 58 * ep2) * aa ** 5 / 120) + 500000.0
    northing = k0 * (m + n * np.tan(lat) * (
        aa * aa / 2 + (5 - t + 9 * c + 4 * c * c) * aa ** 4 / 24
        + (61 - 58 * t + t * t + 600 * c - 330 * ep2) * aa ** 6 / 720))
    return easting, northing


def utm_zone(lon):
    return int((float(np.mean(lon)) + 180) / 6) + 1


def read_tracks(paths, stride):
    tracks = []
    for path in paths:
        lat, lon = [], []
        with open(path, newline='') as handle:
            reader = csv.DictReader(handle)
            for i, row in enumerate(reader):
                if i % stride:
                    continue
                try:
                    la, lo = float(row['gps_lat']), float(row['gps_lon'])
                except (KeyError, TypeError, ValueError):
                    continue
                if abs(la) > 1e-6 and math.isfinite(la) and math.isfinite(lo):
                    lat.append(la)
                    lon.append(lo)
        if not lat:
            raise RuntimeError(f'no GPS in {path}')
        tracks.append((os.path.splitext(os.path.basename(path))[0],
                       np.asarray(lat), np.asarray(lon)))
        print(f'{tracks[-1][0]}  {len(lat)} fixes')
    return tracks


def expand_paths(patterns):
    paths = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        paths.extend(matches or [pattern])
    return paths


def track_window(tracks, pad_m, buffer_m, cell):
    lat = np.concatenate([t[1] for t in tracks])
    lon = np.concatenate([t[2] for t in tracks])
    zone = utm_zone(lon)
    east, north = wgs84_to_utm(lat, lon, zone)
    east0 = math.floor((east.min() - pad_m) / cell) * cell
    east1 = math.ceil((east.max() + pad_m) / cell) * cell
    north0 = math.ceil((north.max() + pad_m) / cell) * cell
    north1 = math.floor((north.min() - pad_m) / cell) * cell
    width_m = east1 - east0
    height_m = north0 - north1
    grid_min_x = -buffer_m
    grid_min_y = -buffer_m
    grid_max_x = width_m + buffer_m
    grid_max_y = height_m + buffer_m
    cols = int(round((grid_max_x - grid_min_x) / cell))
    rows = int(round((grid_max_y - grid_min_y) / cell))
    lat_pad = (pad_m + buffer_m) / 111320.0
    lon_pad = lat_pad / max(math.cos(math.radians(float(lat.mean()))), 0.2)
    south, north_ll = float(lat.min() - lat_pad), float(lat.max() + lat_pad)
    west, east_ll = float(lon.min() - lon_pad), float(lon.max() + lon_pad)
    print(f'UTM {zone}N  {width_m:.0f} x {height_m:.0f} m  grid {rows} x {cols}  '
          f'origin E {east0:.0f} N {north0:.0f}')
    return {
        'zone': zone, 'east0': east0, 'north0': north0,
        'grid_min_x': grid_min_x, 'grid_min_y': grid_min_y,
        'grid_max_x': grid_max_x, 'grid_max_y': grid_max_y,
        'cols': cols, 'rows': rows, 'cell': cell, 'buffer_m': buffer_m,
        'bounds_wgs84': [west, south, east_ll, north_ll],
        'lat': lat, 'lon': lon,
    }


def fetch_osm(south, west, north, east, cache_path):
    if os.path.isfile(cache_path):
        print(f'using cached OSM {cache_path}')
        with open(cache_path) as handle:
            return json.load(handle)
    kinds = '|'.join(sorted(ROAD_WIDTH_CELLS))
    query = '''
[out:json][timeout:180];
way["highway"~"{kinds}"]({s},{w},{n},{e});
out geom;
'''.format(kinds=kinds, s=south, w=west, n=north, e=east)
    print(f'downloading OSM {south:.5f},{west:.5f} .. {north:.5f},{east:.5f}')
    body = urllib.parse.urlencode({'data': query}).encode()
    raw = None
    errors = []
    for endpoint in (
            'https://overpass-api.de/api/interpreter',
            'https://overpass.kumi.systems/api/interpreter'):
        req = urllib.request.Request(
            endpoint, data=body, headers={'User-Agent': 'juxta-occupancy/1.0'})
        try:
            with urllib.request.urlopen(req, timeout=240) as response:
                raw = response.read()
            break
        except urllib.error.HTTPError as err:
            errors.append(f'{endpoint} {err.code}')
            print(f'OSM {endpoint} failed: {err.code}')
    if raw is None:
        raise RuntimeError('OSM download failed: {}'.format(', '.join(errors)))
    with open(cache_path, 'wb') as handle:
        handle.write(raw)
    data = json.loads(raw)
    print(f'OSM elements {len(data["elements"])}')
    return data


def fetch_ways(bounds, cache_path):
    if os.path.isfile(cache_path):
        print(f'using cached OSM {cache_path}')
        with open(cache_path) as handle:
            return json.load(handle)
    west, south, east, north = bounds
    query = '''
[out:json][timeout:180];
way["highway"~"^({kinds})$"]["area"!="yes"]({s},{w},{n},{e});
out body;
>;
out skel qt;
'''.format(kinds='|'.join(ROAD_TYPES), s=south, w=west, n=north, e=east)
    body = urllib.parse.urlencode({'data': query}).encode()
    errors = []
    for endpoint in ('https://overpass-api.de/api/interpreter',
                     'https://overpass.private.coffee/api/interpreter',
                     'https://maps.mail.ru/osm/tools/overpass/api/interpreter',
                     'https://overpass.kumi.systems/api/interpreter'):
        req = urllib.request.Request(
            endpoint, data=body, headers={'User-Agent': 'juxta-roads/1.0'})
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                raw = response.read()
        except OSError as err:
            errors.append(f'{endpoint} {err}')
            print(f'OSM {endpoint} failed: {err}')
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            errors.append(f'{endpoint} not json')
            print(f'OSM {endpoint} returned non-JSON')
            continue
        with open(cache_path, 'wb') as handle:
            handle.write(raw)
        return data
    raise RuntimeError('OSM download failed: {}'.format(', '.join(errors)))


def to_px(la, lo, window):
    e, n = wgs84_to_utm(la, lo, window['zone'])
    x = np.asarray(e) - window['east0']
    y = window['north0'] - np.asarray(n)
    cell = window['cell']
    return (x - window['grid_min_x']) / cell, (y - window['grid_min_y']) / cell


def draw_occupancy(osm, window):
    img = Image.new('L', (window['cols'], window['rows']), 1)
    draw = ImageDraw.Draw(img)
    nroads = 0
    for el in osm['elements']:
        tags = el.get('tags') or {}
        width = ROAD_WIDTH_CELLS.get(tags.get('highway'))
        if width is None:
            continue
        geom = el.get('geometry') or []
        if len(geom) < 2:
            continue
        col, row = to_px([p['lat'] for p in geom], [p['lon'] for p in geom], window)
        draw.line(list(zip(col.tolist(), row.tolist())), fill=0, width=width)
        nroads += 1
    occ = np.array(img, dtype=np.uint8)
    print(f'roads {nroads}')
    print(f'free {(occ == 0).mean():.1%}  blocked {(occ == 1).mean():.1%}')
    return occ


def occupancy_metadata(window, tracks, map_id):
    return {
        'map_id': map_id,
        'source_floorplan': 'openstreetmap',
        'grid_min_x': window['grid_min_x'],
        'grid_min_y': window['grid_min_y'],
        'grid_max_x': window['grid_max_x'],
        'grid_max_y': window['grid_max_y'],
        'grid_cell_size_m': window['cell'],
        'grid_rows': window['rows'],
        'grid_cols': window['cols'],
        'grid_buffer_m': window['buffer_m'],
        'llpm': 1.0,
        'world_frame': {
            'origin_lon': 0.0,
            'origin_lat': 0.0,
            'lon_per_meter': 1.0,
            'lat_per_meter': 1.0,
        },
        'world_grid_min_x': window['grid_min_x'],
        'world_grid_min_y': window['grid_min_y'],
        'world_grid_max_x': window['grid_max_x'],
        'world_grid_max_y': window['grid_max_y'],
        'encoding': '0=free, 1=blocked',
        'y_direction': 'down',
        'utm_epsg': 32600 + window['zone'],
        'utm_origin_easting': window['east0'],
        'utm_origin_northing': window['north0'],
        'local_x': 'easting - utm_origin_easting',
        'local_y': 'utm_origin_northing - northing',
        'bounds_wgs84': window['bounds_wgs84'],
        'tracks': [name for name, _, _ in tracks],
        'note': 'Window around the GPS tracks. Roads, highways, and bridges are free. Parks, other green space, water, and buildings are blocked.',
    }


def save_occupancy_figure(occ, tracks, window, png):
    drawn = []
    for name, la, lo in tracks:
        x, y = to_px(la, lo, window)
        drawn.append((name, x * window['cell'] + window['grid_min_x'],
                      y * window['cell'] + window['grid_min_y']))
    fig, ax = plt.subplots(figsize=(14, 9))
    ax.imshow(occ, cmap='gray_r', vmin=0, vmax=1, interpolation='nearest',
              extent=[window['grid_min_x'], window['grid_max_x'],
                      window['grid_max_y'], window['grid_min_y']])
    for i, (name, x, y) in enumerate(drawn):
        color = TRACK_COLORS[i % len(TRACK_COLORS)]
        ax.plot(x, y, color='white', lw=3.4, solid_capstyle='round', zorder=3)
        ax.plot(x, y, color=color, lw=1.7, solid_capstyle='round', zorder=4, label=name)
    ax.set_aspect('equal')
    ax.set_xlabel('x (m, east)')
    ax.set_ylabel('y (m, south)')
    ax.set_title('OSM occupancy')
    ax.legend(loc='upper left', fontsize=8, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(png, dpi=140)
    plt.close(fig)
    print(f'wrote {png}')


def build_graph(data, meta):
    zone = int(meta['utm_epsg']) - 32600
    e0 = float(meta['utm_origin_easting'])
    n0 = float(meta['utm_origin_northing'])
    latlon = {el['id']: (el['lat'], el['lon']) for el in data['elements'] if el['type'] == 'node'}
    ways = [el for el in data['elements'] if el['type'] == 'way'
            and (el.get('tags') or {}).get('highway') in ROAD_TYPES]
    ids = np.array(list(latlon.keys()))
    lat = np.array([latlon[i][0] for i in ids])
    lon = np.array([latlon[i][1] for i in ids])
    east, north = wgs84_to_utm(lat, lon, zone)
    xy = {int(i): (float(e - e0), float(n - n0)) for i, e, n in zip(ids, east, north)}

    use = {}
    for way in ways:
        nodes = way['nodes']
        for k, nid in enumerate(nodes):
            use[nid] = use.get(nid, 0) + (2 if k in (0, len(nodes) - 1) else 1)

    node_index = {}
    nodes_out = {}
    edges = []

    def index(nid):
        if nid not in node_index:
            node_index[nid] = len(node_index)
            nodes_out[node_index[nid]] = list(xy[nid])
        return node_index[nid]

    for way in ways:
        nodes = [nid for nid in way['nodes'] if nid in xy]
        if len(nodes) < 2:
            continue
        start = 0
        for k in range(1, len(nodes)):
            if k == len(nodes) - 1 or use.get(nodes[k], 0) >= 2:
                chain = nodes[start:k + 1]
                pts = [list(xy[nid]) for nid in chain]
                length = sum(math.hypot(pts[j + 1][0] - pts[j][0], pts[j + 1][1] - pts[j][1])
                             for j in range(len(pts) - 1))
                if length > 0.5:
                    edges.append({'n0': index(chain[0]), 'n1': index(chain[-1]),
                                  'pts': pts, 'length': length,
                                  'highway': (way.get('tags') or {}).get('highway', '')})
                start = k
    print(f'{len(ways)} ways -> {len(nodes_out)} nodes, {len(edges)} edges, '
          f'{sum(e["length"] for e in edges):.0f} m')
    return nodes_out, edges


def road_graph_document(nodes, edges, meta):
    graph = {'nodes': nodes, 'edges': edges, 'source': 'openstreetmap',
             'highway': list(ROAD_TYPES)}
    for key in ('utm_epsg', 'utm_origin_easting', 'utm_origin_northing', 'bounds_wgs84'):
        graph[key] = meta[key]
    return graph


def occupancy_north_up(grid, meta):
    """y-down occupancy as x east, y north, matching the road-graph plot."""
    grid = np.flipud(np.asarray(grid)).T
    occupied = grid.astype(np.float64) > 0.5
    res = float(meta['grid_cell_size_m'])
    origin_x = float(meta['grid_min_x'])
    origin_y = -float(meta['grid_max_y'])
    return occupied, res, origin_x, origin_y


def save_road_figure(png, grid, meta, nodes, edges):
    occupied, res, origin_x, origin_y = occupancy_north_up(grid, meta)
    ext = [origin_x, origin_x + occupied.shape[0] * res,
           origin_y, origin_y + occupied.shape[1] * res]
    fig, ax = plt.subplots(figsize=(18, 10))
    ax.imshow(occupied.T, origin='lower', cmap='gray_r', vmin=0, vmax=1.6,
              interpolation='nearest', extent=ext)
    segs = [np.asarray(e['pts']) for e in edges]
    ax.add_collection(LineCollection(segs, colors='#d62728', linewidths=0.9, label='roads'))
    pts = np.asarray(list(nodes.values()))
    ax.scatter(pts[:, 0], pts[:, 1], s=2, c='#1f4e79', zorder=3, label='junctions')
    ax.set_xlim(ext[:2])
    ax.set_ylim(ext[2:])
    ax.set_aspect('equal')
    ax.set_xlabel('x (m, east)')
    ax.set_ylabel('y (m, north)')
    ax.set_title(f'OSM road network: {len(edges)} edges, {len(nodes)} nodes')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    plt.close(fig)
    print(f'wrote {png}')


def write_json(path, obj, indent=None):
    with open(path, 'w') as handle:
        if indent is None:
            json.dump(obj, handle, separators=(',', ':'))
        else:
            json.dump(obj, handle, indent=indent)
    print(f'wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB)')


# ---------------------------------------------------------------------------
# USGS 3DEP image service (ported from mag-baro-init/maginit/usgs_service.py)
# ---------------------------------------------------------------------------

USGS_URL = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
USER_AGENT = "juxta-roads-elevation/1.0"


def _parse_float_tiff(b):
    """Minimal reader for uncompressed float32 TIFF from the USGS service."""
    if b[:4] != b"II*\x00":
        raise ValueError("not a little-endian TIFF")
    off = struct.unpack("<I", b[4:8])[0]
    n = struct.unpack("<H", b[off:off + 2])[0]
    tags = {}
    for i in range(n):
        tag, typ, cnt, val = struct.unpack("<HHII", b[off + 2 + 12 * i: off + 14 + 12 * i])
        size = {1: 1, 2: 1, 3: 2, 4: 4, 12: 8}.get(typ, 4)
        if cnt * size <= 4:
            vals = [val & 0xFFFF] if typ == 3 else [val]
        else:
            vals = list(struct.unpack("<" + {3: "H", 4: "I"}.get(typ, "I") * cnt,
                                      b[val: val + cnt * size])) if typ in (3, 4) else [val]
        tags[tag] = vals
    w, h = tags[256][0], tags[257][0]
    if tags.get(258, [0])[0] != 32 or tags.get(259, [1])[0] != 1 or tags.get(339, [0])[0] != 3:
        raise ValueError("expected uncompressed float32")
    out = np.full((h, w), np.nan, np.float32)
    if 324 in tags:
        tw, th = tags[322][0], tags[323][0]
        across = (w + tw - 1) // tw
        for t_idx, o in enumerate(tags[324]):
            if o == 0 or o + tw * th * 4 > len(b):
                continue
            tile = np.frombuffer(b, "<f4", tw * th, o).reshape(th, tw)
            r0 = (t_idx // across) * th
            c0 = (t_idx % across) * tw
            out[r0:r0 + th, c0:c0 + tw] = tile[:max(min(th, h - r0), 0), :max(min(tw, w - c0), 0)]
    else:
        rps = tags.get(278, [h])[0]
        for s, o in enumerate(tags[273]):
            r0 = s * rps
            nr = min(rps, h - r0)
            out[r0:r0 + nr] = np.frombuffer(b, "<f4", nr * w, o).reshape(nr, w)
    return out


def _fetch_usgs_grid(lat0, lon0, dlat, dlon, ny, nx, rows_per_request=400):
    """Elevation (m), shape (ny, nx), south->north. NaN outside US."""
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()
    out = np.full((ny, nx), np.nan, np.float32)
    nq = int(np.ceil((nx - 1) * dlon / dlat)) + 2
    f = np.arange(nx) * dlon / dlat
    j0 = np.minimum(f.astype(int), nq - 2)
    t = (f - j0).astype(np.float32)
    for i0 in range(0, ny, rows_per_request):
        n = min(rows_per_request, ny - i0)
        bbox = '{:.8f},{:.8f},{:.8f},{:.8f}'.format(
            lon0 - dlat / 2, lat0 + (i0 - 0.5) * dlat,
            lon0 + (nq - 0.5) * dlat, lat0 + (i0 + n - 0.5) * dlat)
        url = ('{}?bbox={}&bboxSR=4326&imageSR=4326&size={},{}&format=tiff&pixelType=F32'
               '&interpolation=RSP_BilinearInterpolation&compression=None&f=image'
               ).format(USGS_URL, bbox, nq, n)
        req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=120, context=ctx) as r:
                    a = _parse_float_tiff(r.read())
                if a.shape != (n, nq):
                    raise ValueError('unexpected size {}'.format(a.shape))
                a = a[::-1]
                out[i0:i0 + n] = a[:, j0] * (1 - t) + a[:, j0 + 1] * t
                break
            except Exception as e:
                print('  USGS rows {}-{}: {}'.format(i0, i0 + n, e))
                time.sleep(2)
        print('  USGS rows {}/{}'.format(min(i0 + n, ny), ny))
    out[~np.isfinite(out) | (np.abs(out) > 9000)] = np.nan
    return out


# ---------------------------------------------------------------------------
# NRCan HRDEM (CanElevation image service)
# ---------------------------------------------------------------------------

NRCAN_URL = "https://datacube.services.geo.ca/ows/elevation"


def _fetch_nrcan_tile(west, south, east, north, cell_m, epsg):
    """One HRDEM tile. Returns (nrows, ncols) float32, row 0 at the north edge.

    WCS 1.1.1, GRIDORIGIN at the upper-left, GRIDOFFSETS (cell, -cell). The
    service answers with a big-endian GeoTIFF, which tifffile reads.
    """
    import io
    import tifffile
    width = int(round((east - west) / cell_m))
    height = int(round((north - south) / cell_m))
    params = [
        ('SERVICE', 'WCS'),
        ('VERSION', '1.1.1'),
        ('REQUEST', 'GetCoverage'),
        ('IDENTIFIER', 'dtm'),
        ('FORMAT', 'image/geotiff'),
        ('BOUNDINGBOX', '{:.3f},{:.3f},{:.3f},{:.3f},urn:ogc:def:crs:EPSG::{}'.format(
            west, south, east, north, epsg)),
        ('GRIDBASECRS', 'urn:ogc:def:crs:EPSG::{}'.format(epsg)),
        ('GRIDTYPE', 'urn:ogc:def:method:WCS:1.1:2dSimpleGrid'),
        ('GRIDCS', 'urn:ogc:def:cs:OGC:0.0:Grid2dSquareCS'),
        ('GRIDORIGIN', '{:.3f},{:.3f}'.format(west, north)),
        ('GRIDOFFSETS', '{:.4f},{:.4f}'.format(cell_m, -cell_m)),
    ]
    url = '{}?{}'.format(NRCAN_URL, urllib.parse.urlencode(params))
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=180) as response:
        raw = response.read()
    grid = np.asarray(tifffile.imread(io.BytesIO(raw)), dtype=np.float32)
    if grid.ndim != 2:
        raise ValueError('expected a 2-d elevation tile, got {}'.format(grid.shape))
    grid = grid[:height, :width]
    grid[~np.isfinite(grid) | (np.abs(grid) > 9000)] = np.nan
    return grid


def _fetch_nrcan_utm(e_left, n_bottom, nx, ny, cell_m, epsg, tile=1000):
    """HRDEM on the map grid. ``out[ix, iy]`` with iy increasing north."""
    if nx < 1 or ny < 1:
        raise ValueError('NRCan grid size must be positive, got {} x {}'.format(nx, ny))
    out = np.full((nx, ny), np.nan, np.float32)
    n_tiles = int(math.ceil(nx / tile) * math.ceil(ny / tile))
    done = 0
    for ix0 in range(0, nx, tile):
        for iy0 in range(0, ny, tile):
            tw = min(tile, nx - ix0)
            th = min(tile, ny - iy0)
            west = e_left + ix0 * cell_m
            south = n_bottom + iy0 * cell_m
            east = west + tw * cell_m
            north = south + th * cell_m
            grid = None
            for attempt in range(3):
                try:
                    grid = _fetch_nrcan_tile(west, south, east, north, cell_m, epsg)
                    break
                except Exception as err:
                    print('  NRCan tile {},{}: {}'.format(ix0, iy0, err))
                    time.sleep(2)
            done += 1
            if grid is None:
                print('  NRCan tile {}/{} failed'.format(done, n_tiles))
                continue
            # Row 0 of the tile is the north edge, so it lands on the high iy side.
            out[ix0:ix0 + tw, iy0:iy0 + th] = grid[::-1, :].T
            print('  NRCan tile {}/{}'.format(done, n_tiles))
    return out


# ---------------------------------------------------------------------------
# DEM fetching and caching
# ---------------------------------------------------------------------------

def _utm_to_wgs84(east, north, zone):
    """Inverse of wgs84_to_utm: UTM easting/northing -> lat/lon (northern hemisphere)."""
    a = 6378137.0
    f = 1 / 298.257223563
    e2 = f * (2 - f)
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    k0 = 0.9996
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    M0 = 0.0  # northern hemisphere
    east = np.asarray(east, dtype=np.float64) - 500000.0
    north = np.asarray(north, dtype=np.float64)
    M = M0 + north / k0
    mu = M / (a * (1 - e2 / 4 - 3 * e2 * e2 / 64 - 5 * e2**3 / 256))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1**3 / 32) * np.sin(2 * mu)
            + (21 * e1**2 / 16 - 55 * e1**4 / 32) * np.sin(4 * mu)
            + (151 * e1**3 / 96) * np.sin(6 * mu))
    C1 = (e2 / (1 - e2)) * np.cos(phi1)**2
    T1 = np.tan(phi1)**2
    N1 = a / np.sqrt(1 - e2 * np.sin(phi1)**2)
    R1 = a * (1 - e2) / (1 - e2 * np.sin(phi1)**2)**1.5
    D = east / (N1 * k0)
    lat = phi1 - (N1 * np.tan(phi1) / R1) * (
        D**2 / 2 - (5 + 3 * T1 + 10 * C1 - 4 * C1**2 - 9 * e2 / (1 - e2)) * D**4 / 24
        + (61 + 90 * T1 + 298 * C1 + 45 * T1**2 - 252 * e2 / (1 - e2) - 3 * C1**2) * D**6 / 720)
    lon = lon0 + (D - (1 + 2 * T1 + C1) * D**3 / 6
                  + (5 - 2 * C1 + 28 * T1 - 3 * C1**2 + 8 * e2 / (1 - e2) + 24 * T1**2) * D**5 / 120) / np.cos(phi1)
    return np.degrees(lat), np.degrees(lon)


def fetch_dem(meta, dem_dir, cell_m=5.0):
    """Fetch or load a cached DEM in the map's UTM frame. Returns (elev, e0, n0, cell_m).

    elev[ix, iy] is in metres, indexed [east, north], same frame as the road graph.
    """
    zone = int(meta['utm_epsg']) - 32600
    e_origin = float(meta['utm_origin_easting'])
    n_origin = float(meta['utm_origin_northing'])
    west, south, east, north = meta['bounds_wgs84']

    # Road points are already local: x = easting - origin, y = northing - origin.
    # Keep the DEM in that same frame. Adding the origin again sends the request to latitude ~99.
    corners_lat = [south, south, north, north]
    corners_lon = [west, east, west, east]
    ce, cn = wgs84_to_utm(corners_lat, corners_lon, zone)
    e_min = float(np.min(ce - e_origin)) - 100
    e_max = float(np.max(ce - e_origin)) + 100
    n_min = float(np.min(cn - n_origin)) - 100
    n_max = float(np.max(cn - n_origin)) + 100

    nx = int(math.ceil((e_max - e_min) / cell_m))
    ny = int(math.ceil((n_max - n_min) / cell_m))

    cache_name = 'dem_{}_z{}_{}x{}.npy'.format(meta['utm_epsg'], zone, nx, ny)
    cache_path = os.path.join(dem_dir, cache_name)
    meta_cache = cache_path.replace('.npy', '_meta.json')

    if os.path.isfile(cache_path):
        print('using cached DEM {}'.format(cache_path))
        elev = np.load(cache_path)
        return elev, e_min, n_min, cell_m

    os.makedirs(dem_dir, exist_ok=True)

    # Canada: ask HRDEM in the map's own UTM grid. A lat/lon WCS 2.0 request
    # is the wrong service, and adding the origin to coordinates that are
    # already absolute sends it to latitude ~99.
    if south > 48.0:
        print('fetching NRCan HRDEM EPSG:{}  {} x {} cells at {:.0f} m'.format(
            meta['utm_epsg'], nx, ny, cell_m))
        elev = _fetch_nrcan_utm(e_min + e_origin, n_min + n_origin, nx, ny, cell_m,
                                int(meta['utm_epsg']))
        np.save(cache_path, elev)
        with open(meta_cache, 'w') as f:
            json.dump({'source': 'nrcan_hrdem', 'e_min': e_min, 'n_min': n_min,
                       'cell_m': cell_m, 'nx': nx, 'ny': ny, 'zone': zone}, f)
        print('wrote {} ({:.1f} MB), elevation {:.1f} to {:.1f} m'.format(
            cache_path, os.path.getsize(cache_path) / 1e6,
            float(np.nanmin(elev)), float(np.nanmax(elev))))
        return elev, e_min, n_min, cell_m

    # Build a lat/lon grid for the UTM extent
    ee = e_min + (np.arange(nx) + 0.5) * cell_m
    nn = n_min + (np.arange(ny) + 0.5) * cell_m
    EE, NN = np.meshgrid(ee, nn, indexing='ij')  # [ix, iy]
    lat_grid, lon_grid = _utm_to_wgs84(EE.ravel() + e_origin, NN.ravel() + n_origin, zone)
    lat_grid = lat_grid.reshape(nx, ny)
    lon_grid = lon_grid.reshape(nx, ny)

    lat_min = float(lat_grid.min()) - 0.001
    lat_max = float(lat_grid.max()) + 0.001
    lon_min = float(lon_grid.min()) - 0.001
    lon_max = float(lon_grid.max()) + 0.001

    dlat = cell_m / 111132.0
    dlon = cell_m / (111320.0 * math.cos(math.radians(0.5 * (lat_min + lat_max))))
    grid_ny = int(math.ceil((lat_max - lat_min) / dlat)) + 1
    grid_nx = int(math.ceil((lon_max - lon_min) / dlon)) + 1

    print('fetching USGS 3DEP for lat {:.4f}-{:.4f}, lon {:.4f}-{:.4f} ({} x {})'.format(
        lat_min, lat_max, lon_min, lon_max, grid_ny, grid_nx))
    dem_ll = _fetch_usgs_grid(lat_min, lon_min, dlat, dlon, grid_ny, grid_nx)
    source_name = 'usgs_3dep'

    # Resample from lat/lon to UTM grid with bilinear interpolation
    fi = (lat_grid - lat_min) / dlat
    fj = (lon_grid - lon_min) / dlon
    filled = np.nan_to_num(dem_ll, nan=0.0)
    nan_mask = np.isnan(dem_ll)
    elev = map_coordinates(filled, [fi.ravel(), fj.ravel()], order=1,
                           mode='nearest', prefilter=False).reshape(nx, ny).astype(np.float32)
    # Mark cells that fell on NaN source pixels
    nan_check = map_coordinates(nan_mask.astype(np.float32), [fi.ravel(), fj.ravel()],
                                order=1, mode='nearest', prefilter=False).reshape(nx, ny)
    elev[nan_check > 0.5] = np.nan

    np.save(cache_path, elev)
    with open(meta_cache, 'w') as f:
        json.dump({'source': source_name, 'e_min': e_min, 'n_min': n_min,
                   'cell_m': cell_m, 'nx': nx, 'ny': ny, 'zone': zone}, f)
    print('wrote {} ({:.1f} MB)'.format(cache_path, os.path.getsize(cache_path) / 1e6))
    return elev, e_min, n_min, cell_m


# ---------------------------------------------------------------------------
# Sample heights along edges
# ---------------------------------------------------------------------------

def sample_edge_heights(pts, elev, e_min, n_min, cell_m, sample_spacing=5.0):
    """Sample the DEM along an edge polyline.

    pts: list of [x, y] in map frame.
    Returns (z_s, z): cumulative distance and height at each sample.
    """
    pts = np.asarray(pts, dtype=np.float64)
    step = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(step)])
    length = cum[-1]
    if length < 0.1:
        return [], []

    n_samples = max(int(math.ceil(length / sample_spacing)), 2)
    s_vals = np.linspace(0, length, n_samples)
    z_vals = np.empty(n_samples, dtype=np.float64)

    for k, s in enumerate(s_vals):
        s = min(max(s, 0.0), cum[-1])
        i = int(np.searchsorted(cum, s, side='right') - 1)
        i = min(max(i, 0), len(pts) - 2)
        span = cum[i + 1] - cum[i]
        t = 0.0 if span < 1e-9 else (s - cum[i]) / span
        x = pts[i, 0] + t * (pts[i + 1, 0] - pts[i, 0])
        y = pts[i, 1] + t * (pts[i + 1, 1] - pts[i, 1])

        # Sample DEM (bilinear)
        fi = (x - e_min) / cell_m - 0.5
        fj = (y - n_min) / cell_m - 0.5
        ix = int(math.floor(fi))
        iy = int(math.floor(fj))
        if ix < 0 or iy < 0 or ix >= elev.shape[0] - 1 or iy >= elev.shape[1] - 1:
            z_vals[k] = np.nan
            continue
        a = fi - ix
        b = fj - iy
        z00 = elev[ix, iy]
        z10 = elev[ix + 1, iy]
        z01 = elev[ix, iy + 1]
        z11 = elev[ix + 1, iy + 1]
        vals = [z00, z10, z01, z11]
        if any(np.isnan(v) for v in vals):
            z_vals[k] = np.nan
        else:
            z_vals[k] = (1 - a) * ((1 - b) * z00 + b * z01) + a * ((1 - b) * z10 + b * z11)

    return [round(float(v), 3) for v in s_vals], [round(float(v), 3) for v in z_vals]


def fill_bridge_tunnel(z_s, z):
    """Replace interior heights with a straight line between endpoints."""
    if len(z) < 2:
        return z
    z = list(z)
    z0 = z[0]
    z1 = z[-1]
    if not math.isfinite(z0) or not math.isfinite(z1):
        return z
    s = z_s
    length = s[-1] - s[0] if len(s) > 1 else 1.0
    for i in range(len(z)):
        t = (s[i] - s[0]) / length if length > 0 else 0.0
        z[i] = round(z0 + t * (z1 - z0), 3)
    return z


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def with_node_elements(data):
    """The OSM cache stores each way's geometry and no node elements.

    ``build_graph`` looks up node lat/lon by id, so a geometry-only cache builds
    zero edges. Synthesize the missing nodes from ``way['geometry']``.
    """
    elements = data.get('elements') or []
    if any(el.get('type') == 'node' for el in elements):
        return data
    nodes = {}
    for el in elements:
        if el.get('type') != 'way':
            continue
        geom = el.get('geometry') or []
        ids = el.get('nodes') or []
        if len(geom) != len(ids):
            continue
        for nid, g in zip(ids, geom):
            nodes[int(nid)] = {'type': 'node', 'id': int(nid), 'lat': g['lat'], 'lon': g['lon']}
    if not nodes:
        raise RuntimeError('OSM cache has neither node elements nor way geometry')
    out = dict(data)
    out['elements'] = list(nodes.values()) + list(elements)
    return out


def _way_local_xy(way, meta, nodes=None):
    """Way geometry in the road-graph frame (easting - origin, northing - origin)."""
    geom = way.get('geometry') or []
    if len(geom) < 2 and nodes:
        geom = [nodes[nid] for nid in (way.get('nodes') or []) if nid in nodes]
    if len(geom) < 2:
        return None
    zone = int(meta['utm_epsg']) - 32600
    e0 = float(meta['utm_origin_easting'])
    n0 = float(meta['utm_origin_northing'])
    lat = np.array([g['lat'] for g in geom], dtype=np.float64)
    lon = np.array([g['lon'] for g in geom], dtype=np.float64)
    east, north = wgs84_to_utm(lat, lon, zone)
    return np.column_stack([east - e0, north - n0])


def tag_bridges_tunnels(edges, data, meta, radius_m=12.0):
    """Mark existing edges that lie on an OSM bridge or tunnel way.

    The cached ways are not the same split as ``*_roads.json``, so tags are
    copied by proximity instead of by edge index.
    """
    nodes = {}
    for el in data.get('elements') or []:
        if el.get('type') == 'node' and 'lat' in el and 'lon' in el:
            nodes[el['id']] = {'lat': el['lat'], 'lon': el['lon']}
    bridge_pts = []
    tunnel_pts = []
    for el in data.get('elements') or []:
        if el.get('type') != 'way':
            continue
        tags = el.get('tags') or {}
        is_bridge = tags.get('bridge') not in (None, '', 'no')
        is_tunnel = tags.get('tunnel') not in (None, '', 'no')
        if not is_bridge and not is_tunnel:
            continue
        xy = _way_local_xy(el, meta, nodes)
        if xy is None:
            continue
        if is_bridge:
            bridge_pts.append(xy)
        if is_tunnel:
            tunnel_pts.append(xy)

    def tree(chunks):
        if not chunks:
            return None
        from scipy.spatial import cKDTree
        return cKDTree(np.vstack(chunks))

    bridge_tree = tree(bridge_pts)
    tunnel_tree = tree(tunnel_pts)
    n_bridge = 0
    n_tunnel = 0
    for edge in edges:
        pts = np.asarray(edge['pts'], dtype=np.float64)
        if len(pts) == 0:
            continue
        step = max(len(pts) // 4, 1)
        probe = pts[::step]
        if bridge_tree is not None:
            dist, _ = bridge_tree.query(probe, distance_upper_bound=radius_m)
            if np.any(dist <= radius_m):
                edge['bridge'] = 'yes'
                n_bridge += 1
        if tunnel_tree is not None:
            dist, _ = tunnel_tree.query(probe, distance_upper_bound=radius_m)
            if np.any(dist <= radius_m):
                edge['tunnel'] = 'yes'
                n_tunnel += 1
    print('tagged {} bridge edges, {} tunnel edges from OSM'.format(n_bridge, n_tunnel))
    return n_bridge, n_tunnel


def build_graph_with_tags(data, meta, extra_tags=('bridge', 'tunnel', 'layer')):
    """build_graph, plus copy extra OSM tags onto each edge."""
    nodes, edges = build_graph(data, meta)

    # Map way IDs to their tags for the extra fields
    ways = [el for el in data['elements'] if el['type'] == 'way'
            and (el.get('tags') or {}).get('highway') in ROAD_TYPES]

    # Rebuild the way->edge mapping to copy tags. The simplest approach:
    # for each edge, check the highway tag (already on the edge) and copy
    # the extra tags from the matching way.
    zone = int(meta['utm_epsg']) - 32600
    e0 = float(meta['utm_origin_easting'])
    n0 = float(meta['utm_origin_northing'])
    latlon = {el['id']: (el['lat'], el['lon']) for el in data['elements'] if el['type'] == 'node'}
    ids = np.array(list(latlon.keys()))
    lat = np.array([latlon[i][0] for i in ids])
    lon = np.array([latlon[i][1] for i in ids])
    east, north = wgs84_to_utm(lat, lon, zone)
    xy = {int(i): (float(e - e0), float(n - n0)) for i, e, n in zip(ids, east, north)}

    use = {}
    for way in ways:
        way_nodes = way['nodes']
        for k, nid in enumerate(way_nodes):
            use[nid] = use.get(nid, 0) + (2 if k in (0, len(way_nodes) - 1) else 1)

    edge_idx = 0
    for way in ways:
        way_nodes = [nid for nid in way['nodes'] if nid in xy]
        if len(way_nodes) < 2:
            continue
        start = 0
        tags = way.get('tags') or {}
        for k in range(1, len(way_nodes)):
            if k == len(way_nodes) - 1 or use.get(way_nodes[k], 0) >= 2:
                chain = way_nodes[start:k + 1]
                pts = [list(xy[nid]) for nid in chain]
                length = sum(math.hypot(pts[j + 1][0] - pts[j][0], pts[j + 1][1] - pts[j][1])
                             for j in range(len(pts) - 1))
                if length > 0.5:
                    if edge_idx < len(edges):
                        for tag_name in extra_tags:
                            if tag_name in tags:
                                edges[edge_idx][tag_name] = tags[tag_name]
                    edge_idx += 1
                start = k

    return nodes, edges


def add_road_elevation(path, dem_dir=None, cell_m=5.0, sample_spacing=5.0):
    """Sample a DEM along the existing road graph and write ``*_roads_z.json``."""
    path = os.path.abspath(path)
    stem = path[:-4] if path.endswith('.npy') else path

    with open(stem + '_metadata.json') as handle:
        meta = json.load(handle)

    osm_cache = stem + '_osm_ways.json'
    if not os.path.isfile(osm_cache):
        print('fetching OSM ways (cache missing)')
        data = fetch_ways(meta['bounds_wgs84'], osm_cache)
    else:
        with open(osm_cache) as handle:
            data = json.load(handle)
    # Keep the existing centreline. Rebuilding from the geometry-only OSM cache
    # does not reproduce it, and a different graph would move every particle.
    existing_roads = stem + '_roads.json'
    if os.path.isfile(existing_roads):
        with open(existing_roads) as handle:
            existing = json.load(handle)
        nodes = existing['nodes']
        edges = existing['edges']
        print('using existing roads: {} edges'.format(len(edges)))
        tag_bridges_tunnels(edges, data, meta)
    else:
        data = with_node_elements(data)
        nodes, edges = build_graph_with_tags(data, meta)

    if dem_dir:
        dem_dir = os.path.abspath(dem_dir)
    else:
        dem_dir = os.path.join(os.path.dirname(path), 'dem')
    elev, e_min, n_min, cell_m = fetch_dem(meta, dem_dir, cell_m)
    print('DEM shape {}, range {:.1f} to {:.1f} m'.format(
        elev.shape, float(np.nanmin(elev)), float(np.nanmax(elev))))

    n_bridge = 0
    n_tunnel = 0
    n_with_z = 0
    for edge in edges:
        z_s, z = sample_edge_heights(edge['pts'], elev, e_min, n_min, cell_m, sample_spacing)
        is_bridge = edge.get('bridge', '') not in ('', 'no')
        is_tunnel = edge.get('tunnel', '') not in ('', 'no')
        if is_bridge or is_tunnel:
            z = fill_bridge_tunnel(z_s, z)
            if is_bridge:
                n_bridge += 1
            if is_tunnel:
                n_tunnel += 1
        edge['z_s'] = z_s
        edge['z'] = z
        if any(math.isfinite(v) for v in z):
            n_with_z += 1

    print('{} edges with heights, {} bridges, {} tunnels'.format(n_with_z, n_bridge, n_tunnel))

    out_path = stem + '_roads_z.json'
    graph = {'nodes': nodes, 'edges': edges, 'source': 'openstreetmap',
             'highway': list(ROAD_TYPES), 'has_elevation': True}
    for key in ('utm_epsg', 'utm_origin_easting', 'utm_origin_northing', 'bounds_wgs84'):
        graph[key] = meta[key]
    with open(out_path, 'w') as handle:
        json.dump(graph, handle, separators=(',', ':'))
    print('wrote {} ({:.1f} MB)'.format(out_path, os.path.getsize(out_path) / 1e6))

    png_path = stem + '_roads_z_profile.png'
    fig, axs = plt.subplots(1, 2, figsize=(16, 6))

    ax = axs[0]
    for edge in edges:
        if edge['z'] and any(math.isfinite(v) for v in edge['z']):
            pts = np.asarray(edge['pts'])
            z = np.array(edge['z'])
            ok = np.isfinite(z)
            if ok.any():
                ax.scatter(pts[0, 0], pts[0, 1], c=[z[ok][0]], cmap='terrain',
                           vmin=float(np.nanmin(elev)), vmax=float(np.nanmax(elev)),
                           s=1, zorder=2)
    segs = [np.asarray(e['pts']) for e in edges]
    colors = []
    for e in edges:
        if e['z'] and any(math.isfinite(v) for v in e['z']):
            zmean = float(np.nanmean([v for v in e['z'] if math.isfinite(v)]))
            colors.append(zmean)
        else:
            colors.append(np.nan)
    colors = np.array(colors)
    ok_edges = np.isfinite(colors)
    if ok_edges.any():
        lc = LineCollection([segs[i] for i in range(len(segs)) if ok_edges[i]],
                            cmap='terrain', linewidths=0.8)
        lc.set_array(colors[ok_edges])
        lc.set_clim(float(np.nanmin(elev)), float(np.nanmax(elev)))
        ax.add_collection(lc)
        fig.colorbar(lc, ax=ax, label='elevation (m)')
    ax.set_aspect('equal')
    ax.set_xlabel('x (m, east)')
    ax.set_ylabel('y (m, north)')
    ax.set_title('Road elevation')

    ax = axs[1]
    all_z = []
    for e in edges:
        all_z.extend([v for v in e.get('z', []) if math.isfinite(v)])
    if all_z:
        ax.hist(all_z, bins=50, edgecolor='none')
    ax.set_xlabel('elevation (m)')
    ax.set_ylabel('count')
    ax.set_title('Height distribution')

    fig.tight_layout()
    fig.savefig(png_path, dpi=120)
    plt.close(fig)
    print('wrote {}'.format(png_path))


def main():
    parser = argparse.ArgumentParser(description='Occupancy grid, metadata, OSM road graph, and road heights.')
    parser.add_argument('inputs', nargs='+', help='Phone CSVs with gps_lat and gps_lon, or one occupancy .npy.')
    parser.add_argument('--out-dir', default=None)
    parser.add_argument('--stem', default='occupancy', help='Output basename inside --out-dir.')
    parser.add_argument('--map-id', default=None, help='metadata map_id. Defaults to --stem.')
    parser.add_argument('--stride', type=int, default=20)
    parser.add_argument('--pad-m', type=float, default=PAD_M)
    parser.add_argument('--dem-dir', default=None, help='Directory for cached DEM tiles (default: dem/ beside the occupancy file).')
    parser.add_argument('--cell-m', type=float, default=5.0, help='DEM cell size in metres.')
    parser.add_argument('--sample-spacing', type=float, default=5.0, help='Height sample spacing along edges (m).')
    args = parser.parse_args()

    if len(args.inputs) == 1 and args.inputs[0].endswith('.npy'):
        add_road_elevation(args.inputs[0], args.dem_dir, args.cell_m, args.sample_spacing)
        return
    if not args.out_dir:
        parser.error('--out-dir is required when building a map from CSVs')
    if any(path.endswith('.npy') for path in args.inputs):
        parser.error('pass either phone CSVs or one occupancy .npy')

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(os.path.abspath(args.out_dir), args.stem)
    tracks = read_tracks(expand_paths(args.inputs), args.stride)
    window = track_window(tracks, args.pad_m, BUFFER_M, CELL_M)
    west, south, east, north = window['bounds_wgs84']
    osm = fetch_osm(south, west, north, east, os.path.join(args.out_dir, 'osm_roads.json'))
    grid = draw_occupancy(osm, window)
    meta = occupancy_metadata(window, tracks, args.map_id or args.stem)
    np.save(stem + '.npy', grid)
    print(f'wrote {stem}.npy')
    write_json(stem + '_metadata.json', meta, indent=2)
    save_occupancy_figure(grid, tracks, window, stem + '.png')

    ways = fetch_ways(meta['bounds_wgs84'], stem + '_osm_ways.json')
    nodes, edges = build_graph(ways, meta)
    write_json(stem + '_roads.json', road_graph_document(nodes, edges, meta))
    save_road_figure(stem + '_roads.png', grid, meta, nodes, edges)
    add_road_elevation(stem + '.npy', args.dem_dir, args.cell_m, args.sample_spacing)


if __name__ == '__main__':
    main()
