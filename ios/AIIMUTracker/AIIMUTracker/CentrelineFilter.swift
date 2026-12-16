import Foundation
import simd

// Centreline particle filter (src/pf/centreline_pf.py) at 10 Hz.
// Continuous per-second noise and a speed-scale state. Below 0.5 m/s the
// particle is held, and heading bias stays within ±30 deg. A magnetometer
// heading older than 0.5 s is not a measurement. GPS weighting is
// optional and matches --gps: after each minute, the first new fix, or
// the held fix after 2 s with its radius widened by speed times age.
// GPS spawn matches --gps_spawn: same weight, and when the accuracy circle
// holds no particle but does hold a centreline, the lowest-weight 5% are
// replaced by new particles on that centreline.
// The magnetometer weight is also optional and matches --mag-road-weight
// and --mag-bias-weight at 1.

struct RoadParticle {
    var edge: Int
    var s: Double
    var direction: Int
    var headingBias: Double
    var headingRate: Double
    var velScale: Double
    var blockedEma = 0.0
    var logW = 0.0
    var x = 0.0
    var y = 0.0
    var magOffset: Double?
}

final class CentrelineFilter {
    private(set) var position = SIMD2<Double>(repeating: 0)
    private var particles: [RoadParticle] = []
    private var rng: GaussianRNG
    private var lastXY = SIMD2<Double>(repeating: 0)
    private var time = 0.0
    private var gpsMinute = 0
    private var gpsDue: Double?
    private let wallOrigin = Date()

    init?(graph: RoadGraph, xy: SIMD2<Double>, seed: UInt64 = 0) {
        var rng = GaussianRNG(seed: seed)
        guard let particles = Self.makeParticles(graph: graph, xy: xy, rng: &rng) else { return nil }
        self.rng = rng
        self.particles = particles
        let estimate = Self.estimate(particles, last: SIMD2(particles[0].x, particles[0].y))
        lastXY = estimate.point
        position = estimate.point
    }

    func step(graph: RoadGraph, vx: Double, vy: Double, dt: Double, gps: SIMD2<Double>?, accuracy: Double, arrival: Date?, useGPS: Bool, gpsSpawn: Bool, magYaw: Double, useMag: Bool, attAge: Double) -> (position: SIMD2<Double>, gpsSpawned: Bool) {
        let scale = 0.1 * sqrt(dt / 0.01)
        let yaw = useMag && magYaw.isFinite ? magYaw : nil
        for index in particles.indices {
            propagate(&particles[index], graph: graph, vx: vx, vy: vy, dt: dt, scale: scale, magYaw: yaw, attAge: attAge)
        }
        time += dt
        var gpsSpawned = false
        if useGPS {
            let arrived = arrival?.timeIntervalSince(wallOrigin)
            if let update = gpsUpdate(t: time, xy: gps, accuracy: accuracy, arrival: arrived, speed: hypot(vx, vy)) {
                if gpsSpawn {
                    gpsSpawned = spawnGPS(graph: graph, gps: update.xy, radius: update.radius, vx: vx, vy: vy)
                }
                applyGPS(update.xy, radius: update.radius)
            }
        }
        let estimate = Self.estimate(particles, last: lastXY)
        lastXY = estimate.point
        position = estimate.point
        resample(graph: graph)
        return (estimate.point, gpsSpawned)
    }

    func reattach(graph: RoadGraph, heading: Double, speed: Double) {
        guard !graph.isEmpty else { return }
        for index in particles.indices {
            var found = graph.hits(x: particles[index].x, y: particles[index].y, radius: 40)
            if found.isEmpty {
                found = graph.hits(x: particles[index].x, y: particles[index].y, radius: 200)
            }
            if let hit = found.min(by: { $0.distance < $1.distance }) {
                particles[index].edge = hit.edge
                particles[index].s = hit.s
                if speed > 1 {
                    let pose = graph.pose(edge: hit.edge, s: hit.s)
                    let along = cos(heading) * pose.tx + sin(heading) * pose.ty
                    particles[index].direction = along >= 0 ? 1 : -1
                }
            } else {
                particles[index].edge = 0
                particles[index].s = 0
            }
            place(&particles[index], on: graph)
        }
        let estimate = Self.estimate(particles, last: lastXY)
        lastXY = estimate.point
        position = estimate.point
    }

    private func propagate(_ part: inout RoadParticle, graph: RoadGraph, vx: Double, vy: Double, dt: Double, scale: Double, magYaw: Double?, attAge: Double) {
        if hypot(vx, vy) < 0.5 {
            place(&part, on: graph)
            part.blockedEma += 0.15 * (0 - part.blockedEma)
            return
        }
        part.headingRate = min(max(
            part.headingRate + rng.normal(scale * 0.0004),
            -0.035), 0.035)
        part.headingBias += part.headingRate * dt + rng.normal(scale * 0.004)
        let biasBound = 30.0 * .pi / 180
        part.headingBias = min(max(part.headingBias, -biasBound), biasBound)
        part.velScale = min(max(part.velScale + rng.normal(scale * 0.012), 0.5), 2)

        let sinBias = sin(part.headingBias)
        let cosBias = cos(part.headingBias)
        let rvx = cosBias * vx - sinBias * vy
        let rvy = sinBias * vx + cosBias * vy
        let speed = hypot(rvx, rvy)
        if speed < 1e-3 {
            place(&part, on: graph)
            part.blockedEma += 0.15 * (0 - part.blockedEma)
            return
        }

        let heading = atan2(rvy, rvx)
        var tangent = place(&part, on: graph)
        let errForward = abs(wrapAngle(heading - atan2(tangent.ty, tangent.tx)))
        let errBack = abs(wrapAngle(heading - atan2(-tangent.ty, -tangent.tx)))
        if errBack + 0.35 < errForward {
            part.direction = -part.direction
            tangent.tx = -tangent.tx
            tangent.ty = -tangent.ty
            part.logW -= 1
        }
        let road = atan2(tangent.ty, tangent.tx)
        let err = wrapAngle(heading - road)
        part.logW -= 0.4 * err * err * dt
        if let magYaw { weighMag(&part, heading: heading, road: road, speed: speed, magYaw: magYaw, dt: dt, attAge: attAge) }
        part.blockedEma += 0.15 * (abs(err) / .pi - part.blockedEma)
        var remaining = speed * part.velScale * dt

        var hops = 0
        while remaining > 1e-6 && hops < 8 {
            hops += 1
            let forward = part.direction > 0
            let room = forward ? graph.length(part.edge) - part.s : part.s
            if remaining <= room + 1e-9 {
                part.s += forward ? remaining : -remaining
                remaining = 0
                break
            }
            remaining -= room
            let node = graph.terminal(edge: part.edge, forward: forward)
            guard let next = chooseExit(graph: graph, node: node, arrival: part.edge, heading: heading) else {
                part.direction = -part.direction
                break
            }
            part.edge = next.edge
            part.direction = next.direction
            part.s = part.direction > 0 ? 0 : graph.length(part.edge)
        }
        place(&part, on: graph)
    }

    private func weighMag(_ part: inout RoadParticle, heading: Double, road: Double, speed: Double, magYaw: Double, dt: Double, attAge: Double) {
        if speed < 3 || !magYaw.isFinite || attAge > 0.5 { return }
        if part.magOffset == nil {
            part.magOffset = wrapAngle(heading - magYaw)
        }
        let ref = magYaw + (part.magOffset ?? 0)
        let cap = 30.0 * .pi / 180
        let roadError = min(abs(wrapAngle(road - ref)), cap)
        let biasError = min(abs(wrapAngle(heading - ref)), cap)
        part.logW -= dt * (1 * roadError * roadError + 1 * biasError * biasError)
    }

    private func chooseExit(graph: RoadGraph, node: Int, arrival: Int, heading: Double) -> (edge: Int, direction: Int)? {
        let options = graph.exits(from: node)
        if options.isEmpty { return nil }
        var logps: [Double] = []
        logps.reserveCapacity(options.count)
        for option in options {
            var pose = graph.pose(edge: option.edge, s: option.direction > 0 ? 0 : graph.length(option.edge))
            if option.direction < 0 {
                pose.tx = -pose.tx
                pose.ty = -pose.ty
            }
            let err = wrapAngle(heading - atan2(pose.ty, pose.tx))
            var logp = -0.5 * (err / 0.5) * (err / 0.5)
            if option.edge == arrival { logp -= 4 }
            logps.append(logp)
        }
        return options[rng.pick(logps: logps)]
    }

    private func gpsUpdate(t: Double, xy: SIMD2<Double>?, accuracy: Double, arrival: Double?, speed: Double) -> (xy: SIMD2<Double>, radius: Double)? {
        let minuteNow = Int(t / 60 + 1e-9)
        if minuteNow > gpsMinute {
            gpsMinute = minuteNow
            gpsDue = Double(gpsMinute) * 60
        }
        guard let due = gpsDue, let xy, let arrival else { return nil }
        let age = t - arrival
        if !accuracy.isFinite || !age.isFinite { return nil }
        let radius: Double
        if arrival >= due - 1e-9 {
            radius = accuracy
        } else if t - due >= 2 {
            radius = accuracy + speed * age
        } else {
            return nil
        }
        gpsDue = nil
        return (xy, radius)
    }

    private func applyGPS(_ gps: SIMD2<Double>, radius: Double) {
        if !radius.isFinite || radius <= 0 { return }
        for index in particles.indices {
            let dx = particles[index].x - gps.x
            let dy = particles[index].y - gps.y
            let excess = max(hypot(dx, dy) - radius, 0)
            let tail = excess / radius
            particles[index].logW -= 0.5 * tail * tail
        }
    }

    // src/pf/centreline_pf.py spawn_gps_particles. Scale and biases match the
    // initial cloud: position 1.5 m, yaw 0.50 rad, heading rate 0.012 rad/s.
    private func spawnGPS(graph: RoadGraph, gps: SIMD2<Double>, radius: Double, vx: Double, vy: Double) -> Bool {
        if particles.isEmpty || !radius.isFinite || radius <= 0 { return false }
        for part in particles where hypot(part.x - gps.x, part.y - gps.y) <= radius {
            return false
        }
        let hits = graph.hits(x: gps.x, y: gps.y, radius: radius)
        if hits.isEmpty { return false }
        let nSpawn = min(particles.count, max(1, Int((0.05 * Double(particles.count)).rounded())))
        let order = particles.indices.sorted { particles[$0].logW < particles[$1].logW }
        var bestLog = -Double.infinity
        for part in particles where part.logW > bestLog { bestLog = part.logW }
        let scale = min(max(Self.estimate(particles, last: lastXY).velScale, 0.5), 2)
        let logps = hits.map { hit -> Double in
            let z = hit.distance / radius
            return -0.5 * z * z
        }
        let speed = hypot(vx, vy)
        let moving = speed >= 1
        let heading = moving ? atan2(vy, vx) : 0.0
        var spawned = 0
        for index in order.prefix(nSpawn) {
            let hit = hits[rng.pick(logps: logps)]
            let length = graph.length(hit.edge)
            let along = min(max(hit.s + rng.normal(1.5), 0), length)
            var part = RoadParticle(
                edge: hit.edge,
                s: along,
                direction: spawnDirection(graph: graph, edge: hit.edge, s: along, heading: heading, moving: moving),
                headingBias: rng.normal(0.50),
                headingRate: rng.normal(0.012),
                velScale: scale
            )
            part.logW = bestLog
            place(&part, on: graph)
            if hypot(part.x - gps.x, part.y - gps.y) > radius {
                part.s = min(max(hit.s, 0), length)
                part.direction = spawnDirection(graph: graph, edge: hit.edge, s: part.s, heading: heading, moving: moving)
                place(&part, on: graph)
            }
            if hypot(part.x - gps.x, part.y - gps.y) > radius { continue }
            particles[index] = part
            spawned += 1
        }
        return spawned > 0
    }

    private func spawnDirection(graph: RoadGraph, edge: Int, s: Double, heading: Double, moving: Bool) -> Int {
        if !moving { return rng.uniform() < 0.5 ? 1 : -1 }
        let pose = graph.pose(edge: edge, s: s)
        let forward = abs(wrapAngle(heading - atan2(pose.ty, pose.tx)))
        let backward = abs(wrapAngle(heading - atan2(-pose.ty, -pose.tx)))
        return forward <= backward ? 1 : -1
    }

    private struct RoadEstimate {
        var point: SIMD2<Double>
        var velScale: Double
        var mass: Double
    }

    private static func estimate(_ particles: [RoadParticle], last: SIMD2<Double>) -> RoadEstimate {
        let weight = normalized(particles.map(\.logW))
        var best = 0
        for index in weight.indices where weight[index] > weight[best] {
            best = index
        }
        let top = cluster(particles, weight: weight, seedX: particles[best].x, seedY: particles[best].y)
        let previous = cluster(particles, weight: weight, seedX: last.x, seedY: last.y)
        if let previous, let top, previous.mass * 2.5 >= top.mass {
            return previous
        }
        return top ?? RoadEstimate(point: SIMD2(particles[best].x, particles[best].y), velScale: particles[best].velScale, mass: 0)
    }

    private static func cluster(_ particles: [RoadParticle], weight: [Double], seedX: Double, seedY: Double) -> RoadEstimate? {
        let radius2 = 2.5 * 2.5
        var mass = 0.0
        var inside: [Int] = []
        for index in particles.indices {
            let dx = particles[index].x - seedX
            let dy = particles[index].y - seedY
            if dx * dx + dy * dy <= radius2 {
                mass += weight[index]
                inside.append(index)
            }
        }
        if inside.isEmpty || mass <= 0 { return nil }
        var bestInside = inside[0]
        var x = 0.0
        var y = 0.0
        for index in inside {
            if weight[index] > weight[bestInside] { bestInside = index }
            let share = weight[index] / mass
            x += share * particles[index].x
            y += share * particles[index].y
        }
        return RoadEstimate(point: SIMD2(x, y), velScale: particles[bestInside].velScale, mass: mass)
    }

    private func resample(graph: RoadGraph) {
        let weight = normalized(particles.map(\.logW))
        var sumSq = 0.0
        for value in weight { sumSq += value * value }
        let ess = 1.0 / sumSq
        let count = particles.count
        if ess >= 0.25 * Double(count) { return }
        var cdf = [Double](repeating: 0, count: count)
        var sum = 0.0
        for index in 0..<count {
            sum += weight[index]
            cdf[index] = sum
        }
        cdf[count - 1] = 1
        let offset = rng.uniform()
        var children: [RoadParticle] = []
        children.reserveCapacity(count)
        var cursor = 0
        for index in 0..<count {
            let draw = (Double(index) + offset) / Double(count)
            while cursor < count - 1 && cdf[cursor] < draw { cursor += 1 }
            var child = particles[cursor]
            child.logW = 0
            child.s += rng.normal(0.03) * Double(child.direction)
            child.s = min(max(child.s, 0), graph.length(child.edge))
            child.headingBias += rng.normal(0.004)
            place(&child, on: graph)
            children.append(child)
        }
        particles = children
    }

    private static func makeParticles(graph: RoadGraph, xy: SIMD2<Double>, rng: inout GaussianRNG) -> [RoadParticle]? {
        var hits = graph.hits(x: xy.x, y: xy.y, radius: 40)
        if hits.isEmpty { hits = graph.hits(x: xy.x, y: xy.y, radius: 160) }
        if hits.isEmpty { return nil }
        let logps = hits.map { hit -> Double in
            let z = hit.distance / 15
            return -0.5 * z * z
        }
        var particles: [RoadParticle] = []
        particles.reserveCapacity(1000)
        for _ in 0..<1000 {
            let hit = hits[rng.pick(logps: logps)]
            let length = graph.length(hit.edge)
            let along = min(max(hit.s + rng.normal(1.5), 0), length)
            var particle = RoadParticle(
                edge: hit.edge,
                s: along,
                direction: rng.uniform() < 0.5 ? 1 : -1,
                headingBias: rng.normal(0.50),
                headingRate: rng.normal(0.012),
                velScale: min(max(1 + rng.normal(0.15), 0.5), 2)
            )
            place(&particle, on: graph)
            particles.append(particle)
        }
        return particles
    }
}

@discardableResult
private func place(_ part: inout RoadParticle, on graph: RoadGraph) -> RoadPose {
    var pose = graph.pose(edge: part.edge, s: part.s)
    if part.direction < 0 {
        pose.tx = -pose.tx
        pose.ty = -pose.ty
    }
    part.x = pose.x
    part.y = pose.y
    return pose
}

private func wrapAngle(_ angle: Double) -> Double {
    let turn = 2 * Double.pi
    var wrapped = (angle + Double.pi).truncatingRemainder(dividingBy: turn)
    if wrapped < 0 { wrapped += turn }
    return wrapped - Double.pi
}

private func normalized(_ logW: [Double]) -> [Double] {
    let count = logW.count
    guard count > 0 else { return [] }
    var peak = -Double.infinity
    for value in logW where value > peak { peak = value }
    let even = 1.0 / Double(count)
    if !peak.isFinite { return Array(repeating: even, count: count) }
    var weight = [Double](repeating: 0, count: count)
    var total = 0.0
    for index in logW.indices {
        let value = exp(logW[index] - peak)
        weight[index] = value
        total += value
    }
    if !total.isFinite || total <= 0 { return Array(repeating: even, count: count) }
    for index in weight.indices { weight[index] /= total }
    return weight
}

struct GaussianRNG {
    private var state: UInt64
    private var spare: Double?

    init(seed: UInt64) {
        state = seed &+ 0x9E3779B97F4A7C15
    }

    mutating func uniform() -> Double {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        z = z ^ (z >> 31)
        return Double(z >> 11) / 9007199254740992.0
    }

    mutating func normal(_ sigma: Double) -> Double {
        if sigma <= 0 { return 0 }
        if let spare {
            self.spare = nil
            return spare * sigma
        }
        var u1 = 0.0
        repeat { u1 = uniform() } while u1 <= Double.leastNonzeroMagnitude
        let u2 = uniform()
        let magnitude = sqrt(-2 * log(u1))
        spare = magnitude * sin(2 * .pi * u2)
        return magnitude * cos(2 * .pi * u2) * sigma
    }

    mutating func pick(logps: [Double]) -> Int {
        var peak = -Double.infinity
        for value in logps where value > peak { peak = value }
        if !peak.isFinite || logps.isEmpty { return 0 }
        var total = 0.0
        var weight = [Double](repeating: 0, count: logps.count)
        for index in logps.indices {
            let value = exp(logps[index] - peak)
            weight[index] = value
            total += value
        }
        if total <= 0 { return 0 }
        var draw = uniform() * total
        for index in weight.indices {
            draw -= weight[index]
            if draw <= 0 { return index }
        }
        return weight.count - 1
    }
}
