"""Occupancy grid, metadata, and OSM road graph for run.py.

    python make_map.py recording.csv --out-dir maps/run --stem occupancy

Reads gps_lat / gps_lon, pads the track, and queries OpenStreetMap twice.
The first query strokes free cells into ``<stem>.npy`` and writes
``<stem>_metadata.json``. The second builds ``<stem>_roads.json``: ways split
at every shared node, in metres, x east and y north from the UTM origin.

Pass ``--map <stem>.npy`` and ``--centreline <stem>_roads.json`` to run.py.
"""
import argparse
import csv
import glob
import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from PIL import Image, ImageDraw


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


def main():
    parser = argparse.ArgumentParser(description='Occupancy grid, metadata, and OSM road graph.')
    parser.add_argument('csv', nargs='+', help='Phone CSVs with gps_lat and gps_lon.')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--stem', default='occupancy', help='Output basename inside --out-dir.')
    parser.add_argument('--map-id', default=None, help='metadata map_id. Defaults to --stem.')
    parser.add_argument('--stride', type=int, default=20)
    parser.add_argument('--pad-m', type=float, default=PAD_M)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(os.path.abspath(args.out_dir), args.stem)
    tracks = read_tracks(expand_paths(args.csv), args.stride)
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


if __name__ == '__main__':
    main()
