import Foundation
import simd

// Driveable OpenStreetMap roads, in true east/north metres from the GPS origin.
// The download and the junction split match src/maps/make_road_network.py.
// A new box is fetched when the car reaches the edge of the boxes already loaded.

struct GeoBox {
    var south: Double
    var west: Double
    var north: Double
    var east: Double

    func covers(lat: Double, lon: Double, margin: Double) -> Bool {
        let dLat = margin / 111_132
        let dLon = margin / (111_320 * max(cos(lat * .pi / 180), 0.2))
        return lat > south + dLat && lat < north - dLat && lon > west + dLon && lon < east - dLon
    }

    static func around(lat: Double, lon: Double, half: Double) -> GeoBox {
        let dLat = half / 111_132
        let dLon = half / (111_320 * max(cos(lat * .pi / 180), 0.2))
        return GeoBox(south: lat - dLat, west: lon - dLon, north: lat + dLat, east: lon + dLon)
    }
}

struct RoadPose {
    var x: Double
    var y: Double
    var tx: Double
    var ty: Double
}

struct RoadHit {
    var edge: Int
    var s: Double
    var distance: Double
}

final class RoadGraph {
    fileprivate struct Edge {
        var pts: [SIMD2<Double>]
        var cum: [Double]
        var length: Double
        var n0: Int
        var n1: Int
        var minX: Double
        var maxX: Double
        var minY: Double
        var maxY: Double
    }

    private struct Cell: Hashable {
        var x: Int
        var y: Int
    }

    private let edges: [Edge]
    private let adj: [Int: [(edge: Int, direction: Int)]]
    private var buckets: [Cell: [Int]] = [:]
    private let cell = 40.0
    var isEmpty: Bool { edges.isEmpty }

    fileprivate init(edges: [Edge], adj: [Int: [(edge: Int, direction: Int)]]) {
        self.edges = edges
        self.adj = adj
        indexEdges()
    }

    func length(_ edge: Int) -> Double {
        edges[edge].length
    }

    func terminal(edge: Int, forward: Bool) -> Int {
        forward ? edges[edge].n1 : edges[edge].n0
    }

    func exits(from node: Int) -> [(edge: Int, direction: Int)] {
        adj[node] ?? []
    }

    func pose(edge: Int, s: Double) -> RoadPose {
        let edge = edges[edge]
        let pts = edge.pts
        let cum = edge.cum
        let clamped = min(max(s, 0), cum[cum.count - 1])
        var lo = 0
        var hi = cum.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if cum[mid] <= clamped { lo = mid + 1 } else { hi = mid }
        }
        let index = min(max(lo - 1, 0), pts.count - 2)
        let span = cum[index + 1] - cum[index]
        let t = span < 1e-9 ? 0 : (clamped - cum[index]) / span
        let x = pts[index].x + t * (pts[index + 1].x - pts[index].x)
        let y = pts[index].y + t * (pts[index + 1].y - pts[index].y)
        var tx = pts[index + 1].x - pts[index].x
        var ty = pts[index + 1].y - pts[index].y
        let norm = hypot(tx, ty)
        if norm > 0 {
            tx /= norm
            ty /= norm
        } else {
            tx = 1
            ty = 0
        }
        return RoadPose(x: x, y: y, tx: tx, ty: ty)
    }

    func hits(x: Double, y: Double, radius: Double) -> [RoadHit] {
        if edges.isEmpty || radius <= 0 { return [] }
        let reach = Int(ceil(radius / cell))
        let cx = Int(floor(x / cell))
        let cy = Int(floor(y / cell))
        var candidates = Set<Int>()
        for ix in (cx - reach)...(cx + reach) {
            for iy in (cy - reach)...(cy + reach) {
                if let list = buckets[Cell(x: ix, y: iy)] {
                    for edge in list { candidates.insert(edge) }
                }
            }
        }
        var found: [RoadHit] = []
        let radius2 = radius * radius
        for edge in candidates {
            let item = edges[edge]
            if item.minX - radius > x || item.maxX + radius < x || item.minY - radius > y || item.maxY + radius < y {
                continue
            }
            var best = radius2
            var along = 0.0
            let pts = item.pts
            let cum = item.cum
            for index in 0..<pts.count - 1 {
                let ax = pts[index].x
                let ay = pts[index].y
                let dx = pts[index + 1].x - ax
                let dy = pts[index + 1].y - ay
                let span2 = dx * dx + dy * dy
                var t = span2 < 1e-12 ? 0 : ((x - ax) * dx + (y - ay) * dy) / span2
                t = min(max(t, 0), 1)
                let px = ax + t * dx
                let py = ay + t * dy
                let dist2 = (px - x) * (px - x) + (py - y) * (py - y)
                if dist2 < best {
                    best = dist2
                    along = cum[index] + t * sqrt(span2)
                }
            }
            if best < radius2 {
                found.append(RoadHit(edge: edge, s: along, distance: sqrt(best)))
            }
        }
        return found
    }

    private func indexEdges() {
        for edge in edges.indices {
            let pts = edges[edge].pts
            var seen = Set<Cell>()
            for index in 0..<pts.count - 1 {
                let x0 = Int(floor(min(pts[index].x, pts[index + 1].x) / cell))
                let x1 = Int(floor(max(pts[index].x, pts[index + 1].x) / cell))
                let y0 = Int(floor(min(pts[index].y, pts[index + 1].y) / cell))
                let y1 = Int(floor(max(pts[index].y, pts[index + 1].y) / cell))
                for ix in x0...x1 {
                    for iy in y0...y1 {
                        let key = Cell(x: ix, y: iy)
                        if seen.insert(key).inserted {
                            buckets[key, default: []].append(edge)
                        }
                    }
                }
            }
        }
    }
}

struct OsmDump {
    var lat: [Int: Double]
    var lon: [Int: Double]
    var ways: [Int: [Int]]

    static func parse(_ data: Data) -> OsmDump? {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let elements = root["elements"] as? [[String: Any]] else { return nil }
        var lat: [Int: Double] = [:]
        var lon: [Int: Double] = [:]
        var ways: [Int: [Int]] = [:]
        for element in elements {
            guard let type = element["type"] as? String, let id = jsonInt(element["id"]) else { continue }
            if type == "node" {
                if let latitude = jsonDouble(element["lat"]), let longitude = jsonDouble(element["lon"]) {
                    lat[id] = latitude
                    lon[id] = longitude
                }
            } else if type == "way" {
                let tags = element["tags"] as? [String: Any]
                guard let highway = tags?["highway"] as? String, RoadStore.roadTypes.contains(highway),
                      (tags?["area"] as? String) != "yes" else { continue }
                guard let rawNodes = element["nodes"] as? [Any] else { continue }
                var nodes: [Int] = []
                nodes.reserveCapacity(rawNodes.count)
                for item in rawNodes {
                    if let node = jsonInt(item) { nodes.append(node) }
                }
                if nodes.count >= 2 { ways[id] = nodes }
            }
        }
        return OsmDump(lat: lat, lon: lon, ways: ways)
    }
}

final class RoadStore {
    static let roadTypes: Set<String> = [
        "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
        "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified",
        "residential", "living_street", "service", "road"
    ]

    private var lat: [Int: Double] = [:]
    private var lon: [Int: Double] = [:]
    private var ways: [Int: [Int]] = [:]

    func clear() {
        lat.removeAll()
        lon.removeAll()
        ways.removeAll()
    }

    func absorb(_ dump: OsmDump) {
        lat.merge(dump.lat) { _, new in new }
        lon.merge(dump.lon) { _, new in new }
        ways.merge(dump.ways) { _, new in new }
    }

    func build(originLat: Double, originLon: Double) -> RoadGraph {
        let metersLat = 111_132.0
        let metersLon = 111_320.0 * cos(originLat * .pi / 180)
        func point(_ node: Int) -> SIMD2<Double>? {
            guard let latitude = lat[node], let longitude = lon[node] else { return nil }
            return SIMD2((longitude - originLon) * metersLon, (latitude - originLat) * metersLat)
        }

        var use: [Int: Int] = [:]
        for nodes in ways.values where nodes.count >= 2 {
            let last = nodes.count - 1
            for (index, node) in nodes.enumerated() {
                use[node, default: 0] += (index == 0 || index == last) ? 2 : 1
            }
        }

        var nodeIndex: [Int: Int] = [:]
        var edges: [RoadGraph.Edge] = []
        var adj: [Int: [(edge: Int, direction: Int)]] = [:]

        func index(_ node: Int) -> Int {
            if let existing = nodeIndex[node] { return existing }
            let assigned = nodeIndex.count
            nodeIndex[node] = assigned
            return assigned
        }

        for nodes in ways.values {
            let kept = nodes.filter { lat[$0] != nil }
            if kept.count < 2 { continue }
            var start = 0
            for indexK in 1..<kept.count {
                if indexK != kept.count - 1 && (use[kept[indexK]] ?? 0) < 2 { continue }
                let chain = Array(kept[start...indexK])
                var pts: [SIMD2<Double>] = []
                pts.reserveCapacity(chain.count)
                for node in chain {
                    if let xy = point(node) { pts.append(xy) }
                }
                if pts.count >= 2 {
                    var cum = [0.0]
                    for index in 1..<pts.count {
                        cum.append(cum[index - 1] + hypot(pts[index].x - pts[index - 1].x, pts[index].y - pts[index - 1].y))
                    }
                    let length = cum[cum.count - 1]
                    if length > 0.5 {
                        var minX = pts[0].x
                        var maxX = minX
                        var minY = pts[0].y
                        var maxY = minY
                        for pt in pts {
                            minX = min(minX, pt.x)
                            maxX = max(maxX, pt.x)
                            minY = min(minY, pt.y)
                            maxY = max(maxY, pt.y)
                        }
                        let edge = edges.count
                        let n0 = index(chain[0])
                        let n1 = index(chain[chain.count - 1])
                        edges.append(RoadGraph.Edge(
                            pts: pts, cum: cum, length: length, n0: n0, n1: n1,
                            minX: minX, maxX: maxX, minY: minY, maxY: maxY
                        ))
                        adj[n0, default: []].append((edge: edge, direction: 1))
                        adj[n1, default: []].append((edge: edge, direction: -1))
                    }
                }
                start = indexK
            }
        }
        return RoadGraph(edges: edges, adj: adj)
    }
}

enum OverpassClient {
    private static let endpoints = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.private.coffee/api/interpreter",
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter"
    ]
    private static let session: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.waitsForConnectivity = true
        config.timeoutIntervalForRequest = 40
        config.timeoutIntervalForResource = 50
        return URLSession(configuration: config)
    }()

    static func load(_ box: GeoBox, completion: @escaping (OsmDump?) -> Void) {
        let kinds = RoadStore.roadTypes.sorted().joined(separator: "|")
        let query = """
        [out:json][timeout:25];
        way["highway"~"^(\(kinds))$"]["area"!="yes"](\(box.south),\(box.west),\(box.north),\(box.east));
        out body;
        >;
        out skel qt;
        """
        var allowed = CharacterSet.urlQueryAllowed
        allowed.remove(charactersIn: "&+")
        let encoded = query.addingPercentEncoding(withAllowedCharacters: allowed) ?? query
        let body = Data("data=\(encoded)".utf8)
        attempt(0, body: body, completion: completion)
    }

    private static func attempt(_ index: Int, body: Data, completion: @escaping (OsmDump?) -> Void) {
        if index >= endpoints.count {
            completion(nil)
            return
        }
        guard let url = URL(string: endpoints[index]) else {
            attempt(index + 1, body: body, completion: completion)
            return
        }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.httpBody = body
        request.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
        request.setValue("AIIMUTracker/1.0", forHTTPHeaderField: "User-Agent")
        session.dataTask(with: request) { data, response, _ in
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            if code == 200, let data, let dump = OsmDump.parse(data) {
                completion(dump)
                return
            }
            attempt(index + 1, body: body, completion: completion)
        }.resume()
    }
}

private func jsonInt(_ value: Any?) -> Int? {
    switch value {
    case let number as Int:
        return number
    case let number as NSNumber:
        return Int(truncatingIfNeeded: number.int64Value)
    default:
        return nil
    }
}

private func jsonDouble(_ value: Any?) -> Double? {
    switch value {
    case let number as Double:
        return number
    case let number as NSNumber:
        return number.doubleValue
    default:
        return nil
    }
}
