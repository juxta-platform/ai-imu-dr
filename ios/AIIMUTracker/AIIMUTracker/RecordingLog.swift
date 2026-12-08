import CoreLocation
import CoreMotion
import Foundation
import simd

// One row per device-motion sample, in the column order of data/our_data.
// iphone_dataset.py reads timestamp (Unix ms), accelerationIncludingGravity
// (m/s^2, CoreMotion sign), rotationRate (deg/s, with x = gamma, y = beta,
// z = alpha), the xTrueNorthZVertical quaternion, GPS, and barometer altitude.
// The attitude frame here is magnetic north. True north is that quaternion
// yawed by the heading declination, which is how the two frames differ in the logs.
// Arbitrary frames stay empty: CoreMotion streams one reference frame at a time.
// The calibrated magnetometer is the device-motion field. The uncalibrated
// columns stay empty so the raw magnetometer is not started beside device motion.

struct Quat {
    var x: Double
    var y: Double
    var z: Double
    var w: Double

    static func zRotation(_ angle: Double) -> Quat {
        Quat(x: 0, y: 0, z: sin(angle / 2), w: cos(angle / 2))
    }

    static func * (lhs: Quat, rhs: Quat) -> Quat {
        Quat(
            x: lhs.w * rhs.x + lhs.x * rhs.w + lhs.y * rhs.z - lhs.z * rhs.y,
            y: lhs.w * rhs.y - lhs.x * rhs.z + lhs.y * rhs.w + lhs.z * rhs.x,
            z: lhs.w * rhs.z + lhs.x * rhs.y - lhs.y * rhs.x + lhs.z * rhs.w,
            w: lhs.w * rhs.w - lhs.x * rhs.x - lhs.y * rhs.y - lhs.z * rhs.z
        )
    }
}

struct DriveSample {
    var timestamp: TimeInterval
    var userAcceleration: SIMD3<Double>
    var gravity: SIMD3<Double>
    var rotationRate: SIMD3<Double>
    var yaw: Double
    var pitch: Double
    var roll: Double
    var quaternion: Quat
    var magneticFrame: Bool
    var declination: Double
    var declinationKnown: Bool
    var headingMag: Double?
    var headingTrue: Double?
    var headingAccuracy: Double?
    var calibratedMag: SIMD3<Double>
    var calibratedMagAccuracy: Int
    var uncalibratedMag: SIMD3<Double>?
    var uncalibratedMagTimestamp: TimeInterval?
    var latitude: Double?
    var longitude: Double?
    var gpsAccuracy: Double?
    var gpsSpeed: Double?
    var gpsCourse: Double?
    var pressureKPa: Double
    var altitude: Double
}

final class DriveRecorder {
    var onSamples: ((Int) -> Void)?

    private let queue = DispatchQueue(label: "aiimu.record")
    private var handle: FileHandle?
    private var url: URL?
    private var count = 0
    private var session = 0

    private static let g = 9.80665
    private static let radToDeg = 180.0 / Double.pi
    private static let unixOffset = Date().timeIntervalSince1970 - ProcessInfo.processInfo.systemUptime
    private static let posix = Locale(identifier: "en_US_POSIX")
    private static let fileStamp: DateFormatter = {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyyMMdd_HHmmss"
        return formatter
    }()

    private static let columns = [
        "id", "timestamp",
        "acceleration_x", "acceleration_y", "acceleration_z",
        "accelerationIncludingGravity_x", "accelerationIncludingGravity_y", "accelerationIncludingGravity_z",
        "rotation_alpha", "rotation_beta", "rotation_gamma",
        "xArbitraryZVertical_euler_alpha_rad", "xArbitraryZVertical_euler_beta_rad", "xArbitraryZVertical_euler_gamma_rad",
        "xArbitraryZVertical_euler_timestamp",
        "xArbitraryZVertical_quat_x", "xArbitraryZVertical_quat_y", "xArbitraryZVertical_quat_z", "xArbitraryZVertical_quat_w",
        "xArbitraryZVertical_quat_timestamp", "xArbitraryZVertical_timestamp",
        "xArbitraryCorrectedZVertical_euler_alpha_rad", "xArbitraryCorrectedZVertical_euler_beta_rad", "xArbitraryCorrectedZVertical_euler_gamma_rad",
        "xArbitraryCorrectedZVertical_euler_timestamp",
        "xArbitraryCorrectedZVertical_quat_x", "xArbitraryCorrectedZVertical_quat_y", "xArbitraryCorrectedZVertical_quat_z", "xArbitraryCorrectedZVertical_quat_w",
        "xArbitraryCorrectedZVertical_quat_timestamp", "xArbitraryCorrectedZVertical_timestamp",
        "xMagneticNorthZVertical_euler_alpha_rad", "xMagneticNorthZVertical_euler_beta_rad", "xMagneticNorthZVertical_euler_gamma_rad",
        "xMagneticNorthZVertical_euler_timestamp",
        "xMagneticNorthZVertical_quat_x", "xMagneticNorthZVertical_quat_y", "xMagneticNorthZVertical_quat_z", "xMagneticNorthZVertical_quat_w",
        "xMagneticNorthZVertical_quat_timestamp", "xMagneticNorthZVertical_timestamp",
        "xTrueNorthZVertical_euler_alpha_rad", "xTrueNorthZVertical_euler_beta_rad", "xTrueNorthZVertical_euler_gamma_rad",
        "xTrueNorthZVertical_euler_timestamp",
        "xTrueNorthZVertical_quat_x", "xTrueNorthZVertical_quat_y", "xTrueNorthZVertical_quat_z", "xTrueNorthZVertical_quat_w",
        "xTrueNorthZVertical_quat_timestamp", "xTrueNorthZVertical_timestamp",
        "rotationRate_alpha", "rotationRate_beta", "rotationRate_gamma",
        "heading_mag", "heading_true", "heading_accuracy",
        "cal_mag_x", "cal_mag_y", "cal_mag_z", "cal_mag_accuracy", "cal_mag_ts",
        "uncal_mag_x", "uncal_mag_y", "uncal_mag_z", "uncal_mag_ts",
        "gps_lat", "gps_lon", "gps_accuracy", "gps_speed", "gps_course",
        "barometer_pressure", "barometer_altitude"
    ]

    func begin() -> Int? {
        queue.sync {
            guard openNew() else { return nil }
            session += 1
            return session
        }
    }

    func append(_ sample: DriveSample, session id: Int) {
        queue.async {
            guard id == self.session else { return }
            self.write(sample)
        }
    }

    func finish(session id: Int) -> (url: URL, count: Int)? {
        queue.sync {
            guard id == session, let url, count > 0 else { return nil }
            try? handle?.close()
            handle = nil
            onSamples?(count)
            return (url, count)
        }
    }

    private func openNew() -> Bool {
        try? handle?.close()
        handle = nil
        let folder = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let url = folder.appendingPathComponent("drive_\(Self.fileStamp.string(from: Date())).csv")
        let header = Self.columns.joined(separator: ",") + "\n"
        guard FileManager.default.createFile(atPath: url.path, contents: Data(header.utf8)),
              let opened = try? FileHandle(forWritingTo: url) else { return false }
        opened.seekToEndOfFile()
        handle = opened
        self.url = url
        count = 0
        return true
    }

    private func write(_ sample: DriveSample) {
        guard handle != nil else { return }
        count += 1
        var fields: [String: String] = [:]
        fields["id"] = String(count)
        fields["timestamp"] = String(Int64(((Self.unixOffset + sample.timestamp) * 1000).rounded()))
        let user = sample.userAcceleration
        let gravity = sample.gravity
        fields["acceleration_x"] = num(user.x * Self.g)
        fields["acceleration_y"] = num(user.y * Self.g)
        fields["acceleration_z"] = num(user.z * Self.g)
        fields["accelerationIncludingGravity_x"] = num((user.x + gravity.x) * Self.g)
        fields["accelerationIncludingGravity_y"] = num((user.y + gravity.y) * Self.g)
        fields["accelerationIncludingGravity_z"] = num((user.z + gravity.z) * Self.g)
        fields["rotation_alpha"] = num(sample.yaw)
        fields["rotation_beta"] = num(sample.pitch)
        fields["rotation_gamma"] = num(sample.roll)
        if sample.magneticFrame {
            fill("xMagneticNorthZVertical", quat: sample.quaternion, yaw: sample.yaw, pitch: sample.pitch, roll: sample.roll, time: sample.timestamp, into: &fields)
            if sample.declinationKnown {
                let turned = Quat.zRotation(-sample.declination) * sample.quaternion
                fill("xTrueNorthZVertical", quat: turned, yaw: wrap(sample.yaw - sample.declination), pitch: sample.pitch, roll: sample.roll, time: sample.timestamp, into: &fields)
            }
        }
        fields["rotationRate_alpha"] = num(sample.rotationRate.z * Self.radToDeg)
        fields["rotationRate_beta"] = num(sample.rotationRate.y * Self.radToDeg)
        fields["rotationRate_gamma"] = num(sample.rotationRate.x * Self.radToDeg)
        if let headingMag = sample.headingMag { fields["heading_mag"] = num(headingMag) }
        if let headingTrue = sample.headingTrue { fields["heading_true"] = num(headingTrue) }
        if let headingAccuracy = sample.headingAccuracy { fields["heading_accuracy"] = num(headingAccuracy) }
        fields["cal_mag_x"] = num(sample.calibratedMag.x)
        fields["cal_mag_y"] = num(sample.calibratedMag.y)
        fields["cal_mag_z"] = num(sample.calibratedMag.z)
        fields["cal_mag_accuracy"] = String(sample.calibratedMagAccuracy)
        fields["cal_mag_ts"] = num(sample.timestamp)
        if let uncalibrated = sample.uncalibratedMag, let stamp = sample.uncalibratedMagTimestamp {
            fields["uncal_mag_x"] = num(uncalibrated.x)
            fields["uncal_mag_y"] = num(uncalibrated.y)
            fields["uncal_mag_z"] = num(uncalibrated.z)
            fields["uncal_mag_ts"] = num(stamp)
        }
        if let latitude = sample.latitude { fields["gps_lat"] = num(latitude) }
        if let longitude = sample.longitude { fields["gps_lon"] = num(longitude) }
        if let gpsAccuracy = sample.gpsAccuracy { fields["gps_accuracy"] = num(gpsAccuracy) }
        if let gpsSpeed = sample.gpsSpeed { fields["gps_speed"] = num(gpsSpeed) }
        if let gpsCourse = sample.gpsCourse { fields["gps_course"] = num(gpsCourse) }
        if sample.pressureKPa.isFinite { fields["barometer_pressure"] = num(sample.pressureKPa * 10) }
        if sample.altitude.isFinite { fields["barometer_altitude"] = num(sample.altitude) }
        let line = Self.columns.map { fields[$0] ?? "" }.joined(separator: ",") + "\n"
        try? handle?.write(contentsOf: Data(line.utf8))
        if count == 1 || count % 100 == 0 {
            try? handle?.synchronize()
            onSamples?(count)
        }
    }

    private func fill(_ prefix: String, quat: Quat, yaw: Double, pitch: Double, roll: Double, time: TimeInterval, into fields: inout [String: String]) {
        fields["\(prefix)_euler_alpha_rad"] = num(yaw)
        fields["\(prefix)_euler_beta_rad"] = num(pitch)
        fields["\(prefix)_euler_gamma_rad"] = num(roll)
        fields["\(prefix)_euler_timestamp"] = num(time)
        fields["\(prefix)_quat_x"] = num(quat.x)
        fields["\(prefix)_quat_y"] = num(quat.y)
        fields["\(prefix)_quat_z"] = num(quat.z)
        fields["\(prefix)_quat_w"] = num(quat.w)
        fields["\(prefix)_quat_timestamp"] = num(time)
        fields["\(prefix)_timestamp"] = num(time)
    }

    private func num(_ value: Double) -> String {
        guard value.isFinite else { return "" }
        return String(format: "%.16g", locale: Self.posix, value)
    }

    private func wrap(_ angle: Double) -> Double {
        let turn = 2 * Double.pi
        var wrapped = (angle + Double.pi).truncatingRemainder(dividingBy: turn)
        if wrapped < 0 { wrapped += turn }
        return wrapped - Double.pi
    }
}
