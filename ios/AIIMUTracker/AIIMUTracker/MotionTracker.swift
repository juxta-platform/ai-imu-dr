import Combine
import CoreLocation
import CoreMotion
import simd
import UIKit

struct TrackUpdate {
    var point: SIMD2<Double>?
    var speed: Double
    var distance: Double
    var altitude: Double
    var stationary: Bool
    var heading: SIMD2<Double>
    var roadPoint: SIMD2<Double>? = nil
    var roadNote: String? = nil
    var clearRoadNote = false
    var gpsSpawned = false
}

final class MotionTracker: NSObject, ObservableObject, CLLocationManagerDelegate {
    @Published var path: [SIMD2<Double>] = []
    @Published var coordinates: [CLLocationCoordinate2D] = []
    @Published var origin: CLLocationCoordinate2D?
    @Published var mapCenter: CLLocationCoordinate2D?
    @Published var speed = 0.0
    @Published var distance = 0.0
    @Published var altitude = 0.0
    @Published var stationary = false
    @Published var running = false
    @Published var heading = SIMD2<Double>(1, 0)
    @Published var sensorError: String?
    @Published var waitingForGPS = false
    @Published var roadCoordinates: [CLLocationCoordinate2D] = []
    @Published var roadNote: String?
    @Published var useGPS = false
    @Published var useMag = false
    @Published var recordingURL: URL?
    @Published var recordedSamples = 0
    @Published var gpsSpawnCount = 0
    let northUp: Bool

    private let motion = CMMotionManager()
    private let location = CLLocationManager()
    private let motionQueue: OperationQueue = {
        let queue = OperationQueue()
        queue.name = "aiimu.motion"
        queue.maxConcurrentOperationCount = 1
        queue.qualityOfService = .userInteractive
        return queue
    }()
    private let frame: CMAttitudeReferenceFrame
    private let stateLock = NSLock()
    private var filter: IEKF?
    private var phoneToCar = MountPreset.windshield.phoneToCar
    private var lastTimestamp: TimeInterval?
    private var lastPosition = SIMD3<Double>(repeating: 0)
    private var traveled = 0.0
    private var sampleCount = 0
    private var generation = 0
    private var lastFix: CLLocation?
    private var logFix: CLLocation?
    private var logHeading: CLHeading?
    private var declination = 0.0
    private var declinationFrozen = false
    private var haveDeclination = false
    private var pressureKPa = Double.nan
    private var baroAltitude = Double.nan
    private let altimeter = CMAltimeter()
    private let altimeterQueue: OperationQueue = {
        let queue = OperationQueue()
        queue.name = "aiimu.altimeter"
        queue.maxConcurrentOperationCount = 1
        return queue
    }()
    private let recorder = DriveRecorder()
    private var recordSession = 0
    private let roadQueue = DispatchQueue(label: "aiimu.roads")
    private let roads = RoadStore()
    private var graph: RoadGraph?
    private var pf: CentrelineFilter?
    private var loadedBoxes: [GeoBox] = []
    private var fetching = false
    private var fetchID = 0
    private var retryAt = Date.distantPast
    private var haveAnchor = false
    private var anchorLat = 0.0
    private var anchorLon = 0.0
    private var alignReady = false
    private var pfDisp = SIMD2<Double>(repeating: 0)
    private var pfClock = 0.0
    private var pfElapsed = 0.0
    private var pfMarks = 0
    private var initClock = 0.0
    private var travelHeading = 0.0
    private var travelSpeed = 0.0
    private var gpsEast = 0.0
    private var gpsNorth = 0.0
    private var gpsWeight = false
    private var gpsSpawn = false
    private var magWeight = false
    private var magYaw = Double.nan
    private var lastAttitudeTime: TimeInterval?
    private var gpsAccuracy = -1.0
    private var gpsStamp = Date.distantPast
    private var lastRoadENU: SIMD2<Double>?
    private let roadHalfM = 2_000.0
    private let roadMarginM = 700.0

    override init() {
        let available = CMMotionManager.availableAttitudeReferenceFrames()
        if available.contains(.xMagneticNorthZVertical) {
            frame = .xMagneticNorthZVertical
            northUp = true
        } else {
            frame = .xArbitraryZVertical
            northUp = false
        }
        super.init()
        if !northUp { alignReady = true }
        recorder.onSamples = { [weak self] count in
            DispatchQueue.main.async { self?.recordedSamples = count }
        }
        location.delegate = self
        location.desiredAccuracy = kCLLocationAccuracyBest
        location.headingFilter = 5
        location.distanceFilter = 5
    }

    func prepare() {
        location.requestWhenInUseAuthorization()
        location.startUpdatingLocation()
        location.startUpdatingHeading()
        startAltimeter()
    }

    func start() {
        guard !running else { return }
        guard motion.isDeviceMotionAvailable else {
            sensorError = "This device has no motion sensors."
            return
        }
        sensorError = nil
        stateLock.lock()
        let fresh = filter == nil
        lastTimestamp = nil
        stateLock.unlock()
        if fresh {
            origin = nil
            coordinates = []
            declinationFrozen = false
            if let fix = lastFix, fix.horizontalAccuracy >= 0, fix.horizontalAccuracy < 100 {
                setOrigin(fix.coordinate)
            } else {
                waitingForGPS = true
            }
        }
        guard let session = recorder.begin() else {
            sensorError = "Could not open a CSV for this drive."
            return
        }
        recordSession = session
        recordedSamples = 0
        recordingURL = nil
        motion.deviceMotionUpdateInterval = 0.01
        UIApplication.shared.isIdleTimerDisabled = true
        running = true
        let loggingSession = session
        motion.startDeviceMotionUpdates(using: frame, to: motionQueue) { [weak self] sample, error in
            guard let self else { return }
            if let error {
                DispatchQueue.main.async {
                    self.sensorError = error.localizedDescription
                }
                return
            }
            guard let sample else { return }
            self.stateLock.lock()
            let generation = self.generation
            let output = self.ingest(sample, recordSession: loggingSession)
            self.stateLock.unlock()
            if let box = output.fetch { self.beginFetch(box) }
            guard let update = output.update else { return }
            DispatchQueue.main.async { [weak self] in
                self?.apply(update, generation: generation)
            }
        }
    }

    func stop() {
        motion.stopDeviceMotionUpdates()
        UIApplication.shared.isIdleTimerDisabled = false
        running = false
        waitingForGPS = false
        let session = recordSession
        motionQueue.addOperation { [weak self] in
            guard let self else { return }
            let finished = self.recorder.finish(session: session)
            DispatchQueue.main.async {
                guard let finished, self.recordSession == session, !self.running else { return }
                self.recordingURL = finished.url
                self.recordedSamples = finished.count
            }
        }
    }

    func shutdown() {
        stop()
        location.stopUpdatingLocation()
        location.stopUpdatingHeading()
        altimeter.stopRelativeAltitudeUpdates()
    }

    func reset() {
        clearFilter()
        clearPublished()
    }

    func setUseGPS(_ on: Bool) {
        stateLock.lock()
        gpsWeight = on
        gpsSpawn = on
        stateLock.unlock()
        useGPS = on
    }

    func setUseMag(_ on: Bool) {
        stateLock.lock()
        magWeight = on
        stateLock.unlock()
        useMag = on
    }

    func use(mount preset: MountPreset) {
        stateLock.lock()
        phoneToCar = preset.phoneToCar
        stateLock.unlock()
        clearFilter()
        clearPublished()
    }

    private func clearFilter() {
        stateLock.lock()
        generation += 1
        fetchID += 1
        fetching = false
        filter = nil
        pf = nil
        graph = nil
        loadedBoxes = []
        haveAnchor = false
        if northUp { alignReady = false }
        retryAt = .distantPast
        pfDisp = .zero
        pfClock = 0
        pfElapsed = 0
        pfMarks = 0
        initClock = 0
        travelSpeed = 0
        lastTimestamp = nil
        lastPosition = .zero
        traveled = 0
        sampleCount = 0
        stateLock.unlock()
        roadQueue.async { [roads] in roads.clear() }
    }

    private func clearPublished() {
        path = []
        coordinates = []
        roadCoordinates = []
        lastRoadENU = nil
        roadNote = nil
        origin = nil
        speed = 0
        distance = 0
        altitude = 0
        stationary = false
        heading = SIMD2(1, 0)
        waitingForGPS = false
        declinationFrozen = false
        gpsSpawnCount = 0
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard let fix = locations.last, fix.horizontalAccuracy >= 0 else { return }
        let applyFix = {
            self.stateLock.lock()
            self.logFix = fix
            let usable = fix.horizontalAccuracy < 100
            if usable {
                self.lastFix = fix
                if self.haveAnchor { self.rememberGpsLocked(fix) }
            }
            let box = usable ? self.boxIfNeededLocked(lat: fix.coordinate.latitude, lon: fix.coordinate.longitude) : nil
            self.stateLock.unlock()
            guard usable else { return }
            self.mapCenter = fix.coordinate
            if let box { self.beginFetch(box) }
            guard self.running, self.origin == nil else { return }
            self.setOrigin(fix.coordinate)
        }
        if Thread.isMainThread {
            applyFix()
        } else {
            DispatchQueue.main.async(execute: applyFix)
        }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateHeading newHeading: CLHeading) {
        let angle = newHeading.trueHeading >= 0
            ? declinationAngle(trueHeading: newHeading.trueHeading, magneticHeading: newHeading.magneticHeading)
            : nil
        let applyHeading = {
            self.stateLock.lock()
            self.logHeading = newHeading
            guard let angle else {
                self.stateLock.unlock()
                return
            }
            self.haveDeclination = true
            guard !self.declinationFrozen else {
                self.stateLock.unlock()
                return
            }
            self.declination = angle
            guard self.haveAnchor else {
                self.stateLock.unlock()
                return
            }
            self.declinationFrozen = true
            self.alignReady = true
            self.stateLock.unlock()
            self.rebuildCoordinates()
            self.motionQueue.addOperation { self.tryStartPF() }
        }
        if Thread.isMainThread {
            applyHeading()
        } else {
            DispatchQueue.main.async(execute: applyHeading)
        }
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        let denied = manager.authorizationStatus == .denied || manager.authorizationStatus == .restricted
        DispatchQueue.main.async {
            if denied {
                self.sensorError = "Location is off, so the track cannot be placed on the map."
                self.waitingForGPS = false
            }
        }
    }

    private func setOrigin(_ coordinate: CLLocationCoordinate2D) {
        origin = coordinate
        waitingForGPS = false
        stateLock.lock()
        anchorLat = coordinate.latitude
        anchorLon = coordinate.longitude
        haveAnchor = true
        if let fix = lastFix { rememberGpsLocked(fix) }
        if let heading = location.heading, heading.trueHeading >= 0 {
            declination = declinationAngle(trueHeading: heading.trueHeading, magneticHeading: heading.magneticHeading)
            declinationFrozen = true
            alignReady = true
        }
        let box = boxIfNeededLocked(lat: coordinate.latitude, lon: coordinate.longitude)
        stateLock.unlock()
        rebuildCoordinates()
        rebuildGraph()
        if let box { beginFetch(box) }
    }

    private func declinationAngle(trueHeading: CLLocationDirection, magneticHeading: CLLocationDirection) -> Double {
        var degrees = trueHeading - magneticHeading
        if degrees > 180 { degrees -= 360 }
        if degrees < -180 { degrees += 360 }
        return degrees * .pi / 180
    }

    private func rebuildCoordinates() {
        guard let origin else {
            coordinates = []
            return
        }
        coordinates = path.map { coordinate(east: $0.x, north: $0.y, origin: origin) }
    }

    // Magnetic-north ENU from the filter, rotated into true north for the map.
    private func coordinate(east: Double, north: Double, origin: CLLocationCoordinate2D) -> CLLocationCoordinate2D {
        let trueEast = east * cos(declination) + north * sin(declination)
        let trueNorth = -east * sin(declination) + north * cos(declination)
        let metersPerDegreeLat = 111_132.0
        let metersPerDegreeLon = 111_320.0 * cos(origin.latitude * .pi / 180)
        return CLLocationCoordinate2D(
            latitude: origin.latitude + trueNorth / metersPerDegreeLat,
            longitude: origin.longitude + trueEast / metersPerDegreeLon
        )
    }

    private struct IngestOutput {
        var update: TrackUpdate? = nil
        var fetch: GeoBox? = nil
    }

    private func ingest(_ sample: CMDeviceMotion, recordSession: Int) -> IngestOutput {
        capture(sample, recordSession: recordSession)
        rememberMagYaw(sample)
        let g = 9.80655
        let phoneGyro = SIMD3(sample.rotationRate.x, sample.rotationRate.y, sample.rotationRate.z)
        // CoreMotion gravity at rest, screen up, is about (0, 0, -1) g.
        // Negating (userAcceleration + gravity) matches the KITTI specific-force sign.
        let phoneForce = SIMD3(
            -(sample.userAcceleration.x + sample.gravity.x) * g,
            -(sample.userAcceleration.y + sample.gravity.y) * g,
            -(sample.userAcceleration.z + sample.gravity.z) * g
        )
        let gyro = phoneToCar * phoneGyro
        let specificForce = phoneToCar * phoneForce

        if filter == nil {
            let rotation = carRotation(sample)
            var created = IEKF(carToEnu: rotation)
            created.observe(gyro: gyro, specificForce: specificForce)
            filter = created
            lastTimestamp = sample.timestamp
            lastPosition = .zero
            sampleCount = 0
            return IngestOutput(update: TrackUpdate(
                point: SIMD2(0, 0),
                speed: 0,
                distance: 0,
                altitude: 0,
                stationary: false,
                heading: SIMD2(rotation[0, 0], rotation[1, 0])
            ))
        }

        let dt = sample.timestamp - (lastTimestamp ?? sample.timestamp)
        lastTimestamp = sample.timestamp
        guard dt > 0, dt < 0.05, var iekf = filter else { return IngestOutput() }
        let rpy = toRPY(carRotation(sample))
        iekf.step(gyro: gyro, specificForce: specificForce, dt: dt, roll: rpy.roll, pitch: rpy.pitch)
        filter = iekf

        let step = iekf.p - lastPosition
        traveled += simd_length(SIMD2(step.x, step.y))
        lastPosition = iekf.p
        sampleCount += 1

        var roadPoint: SIMD2<Double>?
        var roadNote: String?
        var clearRoadNote = false
        var gpsSpawned = false
        var justCreated = false
        if haveAnchor, alignReady, pf == nil, let graph {
            initClock += dt
            if initClock >= 0.5 {
                initClock = 0
                let xy = truePlanar(iekf.p.x, iekf.p.y)
                if let created = CentrelineFilter(graph: graph, xy: xy) {
                    pf = created
                    resetPFSchedule()
                    roadPoint = created.position
                    clearRoadNote = true
                    justCreated = true
                } else {
                    roadNote = "No mapped road nearby yet"
                }
            }
        }
        if !justCreated, let graph, let filterPF = pf {
            let vel = truePlanar(iekf.v.x, iekf.v.y)
            pfDisp += vel * dt
            pfClock += dt
            pfElapsed += dt
            // Same schedule as pf_vec.step_schedule: one step on the first sample
            // at or past each 0.1 s mark, with dt the real time since the last step.
            if pfElapsed >= Double(pfMarks + 1) * 0.1 - 1e-9 {
                while pfElapsed >= Double(pfMarks + 1) * 0.1 - 1e-9 {
                    pfMarks += 1
                }
                let vx = pfDisp.x / pfClock
                let vy = pfDisp.y / pfClock
                let fix = heldGpsLocked()
                let attAge = lastAttitudeTime.map { sample.timestamp - $0 } ?? .infinity
                let stepped = filterPF.step(
                    graph: graph, vx: vx, vy: vy, dt: pfClock,
                    gps: fix?.xy, accuracy: fix?.accuracy ?? .nan, arrival: fix?.stamp,
                    useGPS: gpsWeight, gpsSpawn: gpsSpawn, magYaw: magYaw, useMag: magWeight,
                    attAge: attAge
                )
                roadPoint = stepped.position
                if stepped.gpsSpawned { gpsSpawned = true }
                travelHeading = atan2(vy, vx)
                travelSpeed = hypot(vx, vy)
                pfClock = 0
                pfDisp = .zero
            }
        }
        let here = pf?.position ?? truePlanar(iekf.p.x, iekf.p.y)
        let fetch = planarBoxLocked(east: here.x, north: here.y)
        let uiTick = sampleCount % 5 == 0
        guard uiTick || roadPoint != nil || roadNote != nil || clearRoadNote || gpsSpawned else {
            return IngestOutput(fetch: fetch)
        }
        return IngestOutput(update: TrackUpdate(
            point: sampleCount % 10 == 0 ? SIMD2(iekf.p.x, iekf.p.y) : nil,
            speed: simd_length(SIMD2(iekf.v.x, iekf.v.y)),
            distance: traveled,
            altitude: iekf.p.z,
            stationary: iekf.stationary,
            heading: SIMD2(iekf.Rot[0, 0], iekf.Rot[1, 0]),
            roadPoint: roadPoint,
            roadNote: roadNote,
            clearRoadNote: clearRoadNote,
            gpsSpawned: gpsSpawned
        ), fetch: fetch)
    }

    private func resetPFSchedule() {
        pfDisp = .zero
        pfClock = 0
        pfElapsed = 0
        pfMarks = 0
    }

    private func apply(_ update: TrackUpdate, generation: Int) {
        stateLock.lock()
        let current = self.generation
        stateLock.unlock()
        guard generation == current else { return }
        if let point = update.point {
            path.append(point)
            if let origin {
                coordinates.append(coordinate(east: point.x, north: point.y, origin: origin))
            }
        }
        if let roadPoint = update.roadPoint {
            appendRoad(trueEast: roadPoint.x, trueNorth: roadPoint.y)
        }
        if update.clearRoadNote {
            roadNote = nil
        } else if let roadNote = update.roadNote {
            self.roadNote = roadNote
        }
        speed = update.speed
        distance = update.distance
        altitude = update.altitude
        stationary = update.stationary
        heading = update.heading
        if update.gpsSpawned { gpsSpawnCount += 1 }
    }

    private func capture(_ sample: CMDeviceMotion, recordSession: Int) {
        let quaternion = sample.attitude.quaternion
        let field = sample.magneticField
        let gps = logFix
        let heading = logHeading
        recorder.append(DriveSample(
            timestamp: sample.timestamp,
            userAcceleration: SIMD3(sample.userAcceleration.x, sample.userAcceleration.y, sample.userAcceleration.z),
            gravity: SIMD3(sample.gravity.x, sample.gravity.y, sample.gravity.z),
            rotationRate: SIMD3(sample.rotationRate.x, sample.rotationRate.y, sample.rotationRate.z),
            yaw: sample.attitude.yaw,
            pitch: sample.attitude.pitch,
            roll: sample.attitude.roll,
            quaternion: Quat(x: quaternion.x, y: quaternion.y, z: quaternion.z, w: quaternion.w),
            magneticFrame: northUp,
            declination: declination,
            declinationKnown: haveDeclination,
            headingMag: heading?.magneticHeading,
            headingTrue: heading?.trueHeading,
            headingAccuracy: heading?.headingAccuracy,
            calibratedMag: SIMD3(field.field.x, field.field.y, field.field.z),
            calibratedMagAccuracy: Int(field.accuracy.rawValue),
            uncalibratedMag: nil,
            uncalibratedMagTimestamp: nil,
            latitude: gps?.coordinate.latitude,
            longitude: gps?.coordinate.longitude,
            gpsAccuracy: gps?.horizontalAccuracy,
            gpsSpeed: gps?.speed,
            gpsCourse: gps?.course,
            pressureKPa: pressureKPa,
            altitude: baroAltitude
        ), session: recordSession)
    }

    private func startAltimeter() {
        guard CMAltimeter.isRelativeAltitudeAvailable() else { return }
        altimeter.startRelativeAltitudeUpdates(to: altimeterQueue) { [weak self] data, _ in
            guard let self, let data else { return }
            let pressure = data.pressure.doubleValue
            let altitude = data.relativeAltitude.doubleValue
            self.stateLock.lock()
            self.pressureKPa = pressure
            self.baroAltitude = altitude
            self.stateLock.unlock()
        }
    }

    private func appendRoad(trueEast: Double, trueNorth: Double) {
        let point = SIMD2(trueEast, trueNorth)
        if let last = lastRoadENU, hypot(trueEast - last.x, trueNorth - last.y) < 0.5 { return }
        guard let origin else { return }
        lastRoadENU = point
        let metersPerDegreeLat = 111_132.0
        let metersPerDegreeLon = 111_320.0 * cos(origin.latitude * .pi / 180)
        roadCoordinates.append(CLLocationCoordinate2D(
            latitude: origin.latitude + trueNorth / metersPerDegreeLat,
            longitude: origin.longitude + trueEast / metersPerDegreeLon
        ))
    }

    private func rememberMagYaw(_ sample: CMDeviceMotion) {
        let attitude = sample.attitude.rotationMatrix
        let deviceFromReference = Mat(3, 3, [
            attitude.m11, attitude.m12, attitude.m13,
            attitude.m21, attitude.m22, attitude.m23,
            attitude.m31, attitude.m32, attitude.m33
        ])
        let phoneToEnu = nwuToEnu * deviceFromReference.transposed()
        magYaw = atan2(phoneToEnu[1, 0], phoneToEnu[0, 0]) - declination
        if northUp { lastAttitudeTime = sample.timestamp }
    }

    private func carRotation(_ sample: CMDeviceMotion) -> Mat {
        let attitude = sample.attitude.rotationMatrix
        let deviceFromReference = Mat(3, 3, [
            attitude.m11, attitude.m12, attitude.m13,
            attitude.m21, attitude.m22, attitude.m23,
            attitude.m31, attitude.m32, attitude.m33
        ])
        return carToEnu(deviceFromReference: deviceFromReference, phoneToCar: phoneToCar)
    }

    private func truePlanar(_ east: Double, _ north: Double) -> SIMD2<Double> {
        let c = cos(declination)
        let s = sin(declination)
        return SIMD2(east * c + north * s, -east * s + north * c)
    }

    private func rememberGpsLocked(_ fix: CLLocation) {
        guard haveAnchor else { return }
        gpsNorth = (fix.coordinate.latitude - anchorLat) * 111_132
        gpsEast = (fix.coordinate.longitude - anchorLon) * 111_320 * cos(anchorLat * .pi / 180)
        gpsStamp = fix.timestamp
        gpsAccuracy = fix.horizontalAccuracy
    }

    private func heldGpsLocked() -> (xy: SIMD2<Double>, accuracy: Double, stamp: Date)? {
        guard gpsAccuracy > 0, gpsStamp != .distantPast else { return nil }
        return (SIMD2(gpsEast, gpsNorth), gpsAccuracy, gpsStamp)
    }

    private func boxIfNeededLocked(lat: Double, lon: Double) -> GeoBox? {
        guard !fetching, Date() >= retryAt else { return nil }
        for box in loadedBoxes where box.covers(lat: lat, lon: lon, margin: roadMarginM) {
            return nil
        }
        return GeoBox.around(lat: lat, lon: lon, half: roadHalfM)
    }

    private func planarBoxLocked(east: Double, north: Double) -> GeoBox? {
        guard haveAnchor else { return nil }
        let lat = anchorLat + north / 111_132
        let lon = anchorLon + east / (111_320 * cos(anchorLat * .pi / 180))
        return boxIfNeededLocked(lat: lat, lon: lon)
    }

    private func beginFetch(_ box: GeoBox) {
        stateLock.lock()
        if fetching {
            stateLock.unlock()
            return
        }
        fetching = true
        fetchID += 1
        let id = fetchID
        let extending = pf != nil
        stateLock.unlock()
        DispatchQueue.main.async {
            self.roadNote = extending ? "Extending the road map" : "Downloading nearby roads"
        }
        OverpassClient.load(box) { [weak self] dump in
            self?.roadQueue.async {
                self?.finishFetch(dump, box: box, id: id)
            }
        }
    }

    private func finishFetch(_ dump: OsmDump?, box: GeoBox, id: Int) {
        stateLock.lock()
        let current = fetchID
        let anchor = haveAnchor ? (anchorLat, anchorLon) : nil
        stateLock.unlock()
        guard id == current else { return }
        guard let dump else {
            motionQueue.addOperation { [weak self] in
                guard let self else { return }
                self.stateLock.lock()
                let still = id == self.fetchID
                if still {
                    self.fetching = false
                    self.retryAt = Date().addingTimeInterval(20)
                }
                self.stateLock.unlock()
                guard still else { return }
                DispatchQueue.main.async {
                    self.roadNote = "Could not download roads. Will retry."
                }
            }
            return
        }
        roads.absorb(dump)
        let graph: RoadGraph? = anchor.flatMap { lat, lon in
            let built = roads.build(originLat: lat, originLon: lon)
            return built.isEmpty ? nil : built
        }
        motionQueue.addOperation { [weak self] in
            self?.installFetch(graph, box: box, id: id)
        }
    }

    private func installFetch(_ graph: RoadGraph?, box: GeoBox, id: Int) {
        stateLock.lock()
        guard id == fetchID else {
            stateLock.unlock()
            return
        }
        fetching = false
        loadedBoxes.append(box)
        if let graph {
            self.graph = graph
            if pf != nil {
                pf?.reattach(graph: graph, heading: travelHeading, speed: travelSpeed)
            }
        }
        let hasFilter = pf != nil
        let hasGraph = self.graph != nil
        let anchored = haveAnchor
        stateLock.unlock()
        if hasFilter {
            DispatchQueue.main.async { self.roadNote = nil }
        } else if hasGraph {
            tryStartPF()
        } else if anchored {
            DispatchQueue.main.async { self.roadNote = "No mapped road in this area yet" }
        } else {
            DispatchQueue.main.async { self.roadNote = "Roads downloaded" }
        }
    }

    private func rebuildGraph() {
        stateLock.lock()
        guard haveAnchor else {
            stateLock.unlock()
            return
        }
        let lat = anchorLat
        let lon = anchorLon
        let id = fetchID
        stateLock.unlock()
        roadQueue.async { [weak self] in
            guard let self else { return }
            self.stateLock.lock()
            let still = self.fetchID == id && self.haveAnchor
            self.stateLock.unlock()
            guard still else { return }
            let built = self.roads.build(originLat: lat, originLon: lon)
            guard !built.isEmpty else { return }
            self.motionQueue.addOperation {
                self.stateLock.lock()
                guard self.fetchID == id, self.haveAnchor else {
                    self.stateLock.unlock()
                    return
                }
                self.graph = built
                self.pf?.reattach(graph: built, heading: self.travelHeading, speed: self.travelSpeed)
                let hasFilter = self.pf != nil
                self.stateLock.unlock()
                if hasFilter {
                    DispatchQueue.main.async { self.roadNote = nil }
                } else {
                    self.tryStartPF()
                }
            }
        }
    }

    private func tryStartPF() {
        stateLock.lock()
        guard alignReady, pf == nil, let graph else {
            let waiting = self.graph != nil && !alignReady && pf == nil
            stateLock.unlock()
            if waiting {
                DispatchQueue.main.async { self.roadNote = "Waiting for heading to align the roads" }
            }
            return
        }
        let xy = truePlanar(filter?.p.x ?? 0, filter?.p.y ?? 0)
        guard let created = CentrelineFilter(graph: graph, xy: xy) else {
            stateLock.unlock()
            DispatchQueue.main.async { self.roadNote = "No mapped road nearby yet" }
            return
        }
        pf = created
        resetPFSchedule()
        let pos = created.position
        stateLock.unlock()
        DispatchQueue.main.async {
            self.roadNote = nil
            self.appendRoad(trueEast: pos.x, trueNorth: pos.y)
        }
    }
}
