import simd

// Invariant extended Kalman filter from src/utils_numpy_filter.py, with the
// KITTIParameters covariances used by main_iphone.py. Measurement noise is the
// constant lateral/up pair. There is no learned covariance network.
//
// The live step matches the real-time filter: a smoothed stop detector, a hard
// stop, phone roll and pitch when the tilt gap exceeds 5 deg, a level update
// at the start of each stop, and a causal jolt skip.
//
// State layout matches the numpy filter: rotation, velocity, position,
// gyro bias, accelerometer bias, car-to-IMU rotation, car-to-IMU translation.
// Navigation frame is ENU, z up. The car frame is x forward, y left, z up.

enum MountPreset: String, CaseIterable, Identifiable {
    case windshield
    case flatForward
    case flatLeft

    var id: String { rawValue }

    var title: String {
        switch self {
        case .windshield: return "Windshield, screen facing you"
        case .flatForward: return "Flat, top of phone forward"
        case .flatLeft: return "Flat, top of phone to the left"
        }
    }

    var detail: String {
        switch self {
        case .windshield:
            return "Phone upright, top up, screen facing you."
        case .flatForward:
            return "Phone screen up, top of the phone toward the front of the car."
        case .flatLeft:
            return "Phone screen up, top of the phone toward the left side of the car."
        }
    }

    // Maps a phone-frame vector (x right, y toward the top, z out of the screen)
    // into the car frame (x forward, y left, z up).
    var phoneToCar: Mat {
        switch self {
        case .windshield:
            return Mat(3, 3, [
                0, 0, -1,
                -1, 0, 0,
                0, 1, 0
            ])
        case .flatForward:
            return Mat(3, 3, [
                0, 1, 0,
                -1, 0, 0,
                0, 0, 1
            ])
        case .flatLeft:
            return Mat.eye(3)
        }
    }
}

let nwuToEnu = Mat(3, 3, [
    0, -1, 0,
    1, 0, 0,
    0, 0, 1
])

// deviceFromReference takes a north-west-up vector into the phone frame,
// which is how CoreMotion's attitude matrix is defined.
func carToEnu(deviceFromReference: Mat, phoneToCar: Mat) -> Mat {
    let phoneToEnu = nwuToEnu * deviceFromReference.transposed()
    return phoneToEnu * phoneToCar.transposed()
}

struct IEKF {
    var Rot: Mat
    var v = SIMD3<Double>(repeating: 0)
    var p = SIMD3<Double>(repeating: 0)
    var bOmega = SIMD3<Double>(repeating: 0)
    var bAcc = SIMD3<Double>(repeating: 0)
    var RotCI = Mat.eye(3)
    var tCI = SIMD3<Double>(repeating: 0)
    var P: Mat
    var stepIndex = 0
    var zuptWindow = ZUPTWindow()
    var shock = ShockTracker()
    var shockRot: Mat?
    var leveled = false
    var prevZupt = false
    var stationary = false

    static let g = SIMD3<Double>(0, 0, -9.80655)
    // Same fixed measurement noise as run_kf_pf.py: lateral 0.1, vertical 1.0.
    static let covLat = 0.1
    static let covUp = 1.0
    static let zuptCov = 1e-2
    // During a stop, the gyro reading is the gyro bias. 0.03 rad/s matches the current default.
    static let zaruStd = 0.03
    // Phone roll/pitch, every 10th sample, and only when it disagrees by more than 5 deg.
    static let gameRvEvery = 10
    static let gameRvStdDeg = 2.0
    static let tiltGapDeg = 5.0
    // Car frame measured level at the first sample of each stop.
    static let levelStdDeg = 5.0
    static let levelP0Deg = 5.0

    static let Q: Mat = {
        let diagonal: [Double] = [
            2e-4, 2e-4, 2e-4,
            1e-3, 1e-3, 1e-3,
            1e-8, 1e-8, 1e-8,
            1e-6, 1e-6, 1e-6,
            1e-8, 1e-8, 1e-8,
            1e-8, 1e-8, 1e-8
        ]
        var q = Mat(18, 18)
        for i in 0..<18 { q[i, i] = diagonal[i] }
        return q
    }()

    init(carToEnu rotation: Mat) {
        Rot = rotation
        P = Mat(21, 21)
        P[0, 0] = 1e-6
        P[1, 1] = 1e-6
        P[3, 3] = 1e-1
        P[4, 4] = 1e-1
        for i in 9..<12 { P[i, i] = 1e-8 }
        for i in 12..<15 { P[i, i] = 1e-3 }
        for i in 15..<18 { P[i, i] = 1e-5 }
        for i in 18..<21 { P[i, i] = 1e-2 }
    }

    // Sample 0 feeds the detectors only. The first Kalman step is sample 1.
    mutating func observe(gyro: SIMD3<Double>, specificForce: SIMD3<Double>) {
        stationary = zuptWindow.push(gyroNorm: simd_length(gyro), specificForce: specificForce)
        _ = shock.push(gyro: gyro, specificForce: specificForce)
        prevZupt = stationary
    }

    mutating func step(gyro: SIMD3<Double>, specificForce: SIMD3<Double>, dt: Double, roll: Double, pitch: Double) {
        let rotBefore = Rot
        propagate(gyro: gyro, specificForce: specificForce, dt: dt)
        stationary = zuptWindow.push(gyroNorm: simd_length(gyro), specificForce: specificForce)
        let jolted = shock.push(gyro: gyro, specificForce: specificForce)
        stepIndex += 1
        if jolted {
            if shockRot == nil { shockRot = rotBefore }
            prevZupt = stationary
            return
        }
        if let saved = shockRot {
            let dR = Rot.transposed() * saved
            let cosine = min(max((trace3(dR) - 1) / 2, -1), 1)
            inflateMount(acos(cosine))
            shockRot = nil
        }
        if stationary && (!leveled || !prevZupt) {
            if !leveled {
                inflateMount(Self.levelP0Deg * .pi / 180)
                leveled = true
            }
            levelUpdate()
        }
        update(gyro: gyro, stationary: stationary, roll: roll, pitch: pitch)
        if stationary { hardStop() }
        if stepIndex % 100 == 0 {
            Rot = nearestRotation(Rot)
        }
        if stepIndex % 1000 == 0 {
            RotCI = nearestRotation(RotCI)
        }
        prevZupt = stationary
    }

    mutating func propagate(gyro: SIMD3<Double>, specificForce: SIMD3<Double>, dt: Double) {
        let rotPrev = Rot
        let vPrev = v
        let pPrev = p
        let acc = rotPrev * (specificForce - bAcc) + Self.g
        v = vPrev + acc * dt
        p = pPrev + vPrev * dt + 0.5 * acc * dt * dt
        Rot = rotPrev * so3exp((gyro - bOmega) * dt)
        P = propagateCov(rotPrev: rotPrev, vPrev: vPrev, pPrev: pPrev, dt: dt)
    }

    func propagateCov(rotPrev: Mat, vPrev: SIMD3<Double>, pPrev: SIMD3<Double>, dt: Double) -> Mat {
        var F = Mat(21, 21)
        var G = Mat(21, 18)
        let vSkewRot = skew(vPrev) * rotPrev
        let pSkewRot = skew(pPrev) * rotPrev
        blit(skew(Self.g), into: &F, row: 3, col: 0)
        blit(Mat.eye(3), into: &F, row: 6, col: 3)
        blit(rotPrev, into: &G, row: 3, col: 3)
        blit(-rotPrev, into: &F, row: 3, col: 12)
        blit(rotPrev, into: &G, row: 0, col: 0)
        blit(vSkewRot, into: &G, row: 3, col: 0)
        blit(pSkewRot, into: &G, row: 6, col: 0)
        blit(-rotPrev, into: &F, row: 0, col: 9)
        blit(-vSkewRot, into: &F, row: 3, col: 9)
        blit(-pSkewRot, into: &F, row: 6, col: 9)
        blit(Mat.eye(6), into: &G, row: 9, col: 6)
        blit(Mat.eye(3), into: &G, row: 15, col: 12)
        blit(Mat.eye(3), into: &G, row: 18, col: 15)
        F = dt * F
        G = dt * G
        let F2 = F * F
        let F3 = F2 * F
        let Phi = Mat.eye(21) + F + 0.5 * F2 + (1.0 / 6.0) * F3
        let GQGt = G * Self.Q * G.transposed()
        return Phi * (P + GQGt) * Phi.transposed()
    }

    mutating func update(gyro: SIMD3<Double>, stationary: Bool, roll: Double, pitch: Double) {
        let rotBody = Rot * RotCI
        let vImu = Rot.transposed() * v
        let omega = gyro - bOmega
        let vBody = RotCI.transposed() * vImu + skew(tCI) * omega
        let Omega = skew(omega)
        let HvImu = RotCI.transposed() * skew(vImu)
        let Htci = -skew(tCI)

        if stationary {
            // Zero velocity, then zero angular rate: the gyro equals the gyro bias.
            var H = Mat(6, 21)
            blit(rotBody.transposed(), into: &H, row: 0, col: 3)
            blit(HvImu, into: &H, row: 0, col: 15)
            blit(Htci, into: &H, row: 0, col: 9)
            blit(-Omega, into: &H, row: 0, col: 18)
            H[3, 9] = 1
            H[4, 10] = 1
            H[5, 11] = 1
            var r = Mat(6, 1, [-vBody.x, -vBody.y, -vBody.z, omega.x, omega.y, omega.z])
            var R = Mat(6, 6)
            R[0, 0] = Self.zuptCov
            R[1, 1] = Self.zuptCov
            R[2, 2] = Self.zuptCov
            let zaruVar = Self.zaruStd * Self.zaruStd
            R[3, 3] = zaruVar
            R[4, 4] = zaruVar
            R[5, 5] = zaruVar
            appendGameRv(roll: roll, pitch: pitch, H: &H, r: &r, R: &R)
            stateAndCovUpdate(H: H, r: r, R: R)
        } else {
            var H = Mat(2, 21)
            blitRows(rotBody.transposed(), startRow: 1, rowCount: 2, into: &H, row: 0, col: 3)
            blitRows(HvImu, startRow: 1, rowCount: 2, into: &H, row: 0, col: 15)
            blitRows(Htci, startRow: 1, rowCount: 2, into: &H, row: 0, col: 9)
            blitRows(-Omega, startRow: 1, rowCount: 2, into: &H, row: 0, col: 18)
            var r = Mat(2, 1, [-vBody.y, -vBody.z])
            var R = Mat(2, 2)
            R[0, 0] = Self.covLat
            R[1, 1] = Self.covUp
            appendGameRv(roll: roll, pitch: pitch, H: &H, r: &r, R: &R)
            stateAndCovUpdate(H: H, r: r, R: R)
        }
    }

    mutating func appendGameRv(roll: Double, pitch: Double, H: inout Mat, r: inout Mat, R: inout Mat) {
        if stepIndex % Self.gameRvEvery != 0 { return }
        let yaw = toRPY(Rot).yaw
        let xi = so3Log(fromRPY(roll: roll, pitch: pitch, yaw: yaw) * Rot.transposed())
        if simd_length(SIMD2(xi.x, xi.y)) * 180 / .pi < Self.tiltGapDeg { return }
        var hAtt = Mat(2, 21)
        hAtt[0, 0] = 1
        hAtt[1, 1] = 1
        let variance = (Self.gameRvStdDeg * .pi / 180) * (Self.gameRvStdDeg * .pi / 180)
        var noise = Mat(2, 2)
        noise[0, 0] = variance
        noise[1, 1] = variance
        H = vstack(H, hAtt)
        r = vstack(r, Mat(2, 1, [xi.x, xi.y]))
        R = blockDiag(R, noise)
    }

    mutating func levelUpdate() {
        let rotBody = Rot * RotCI
        let xi = so3Log(fromRPY(roll: 0, pitch: 0, yaw: toRPY(rotBody).yaw) * rotBody.transposed())
        var H = Mat(2, 21)
        H[0, 0] = 1
        H[1, 1] = 1
        for col in 0..<3 {
            H[0, 15 + col] = Rot[0, col]
            H[1, 15 + col] = Rot[1, col]
        }
        var R = Mat(2, 2)
        let variance = (Self.levelStdDeg * .pi / 180) * (Self.levelStdDeg * .pi / 180)
        R[0, 0] = variance
        R[1, 1] = variance
        stateAndCovUpdate(H: H, r: Mat(2, 1, [xi.x, xi.y]), R: R)
    }

    mutating func hardStop() {
        v = .zero
        for i in 0..<21 {
            for j in 3..<6 {
                P[i, j] = 0
                P[j, i] = 0
            }
        }
        for i in 3..<6 { P[i, i] = Self.zuptCov }
    }

    mutating func inflateMount(_ stdRad: Double) {
        let variance = stdRad * stdRad
        P[15, 15] += variance
        P[16, 16] += variance
        P[17, 17] += variance
    }

    mutating func stateAndCovUpdate(H: Mat, r: Mat, R: Mat) {
        let PHt = P * H.transposed()
        let S = H * PHt + R
        guard let solved = solve(S, PHt.transposed()) else { return }
        let K = solved.transposed()
        let dxMat = K * r
        var dx = [Double](repeating: 0, count: 21)
        for i in 0..<21 { dx[i] = dxMat[i, 0] }

        let correction = sen3exp(dx)
        Rot = correction.Rot * Rot
        v = correction.Rot * v + correction.dv
        p = correction.Rot * p + correction.dp
        bOmega += SIMD3(dx[9], dx[10], dx[11])
        bAcc += SIMD3(dx[12], dx[13], dx[14])
        RotCI = so3exp(SIMD3(dx[15], dx[16], dx[17])) * RotCI
        tCI += SIMD3(dx[18], dx[19], dx[20])

        let IKH = Mat.eye(21) - K * H
        var updated = IKH * P * IKH.transposed() + K * R * K.transposed()
        for i in 0..<21 {
            for j in (i + 1)..<21 {
                let symmetric = 0.5 * (updated[i, j] + updated[j, i])
                updated[i, j] = symmetric
                updated[j, i] = symmetric
            }
        }
        P = updated
    }
}

struct ShockTracker {
    // True from the first sample over threshold until 0.1 s after the last. The samples
    // before the jolt are not flagged.
    private var remain = 0
    private let gyroThresh = 1.5
    private let accThresh = 8.0
    private let padN = 10

    mutating func push(gyro: SIMD3<Double>, specificForce: SIMD3<Double>) -> Bool {
        let g = simd_length(IEKF.g)
        let hit = simd_length(gyro) > gyroThresh || abs(simd_length(specificForce) - g) > accThresh
        if hit {
            remain = padN
            return true
        }
        if remain > 0 {
            remain -= 1
            return true
        }
        return false
    }
}

struct ZUPTWindow {
    private var gyro = [Double]()
    private var ax = [Double]()
    private var ay = [Double]()
    private var az = [Double]()
    private var smoothX = [Double]()
    private var smoothY = [Double]()
    private var smoothZ = [Double]()
    // 2 s variance window, after a 0.2 s accelerometer average, at 100 Hz.
    private let capacity = 200
    private let smoothN = 20
    private let accStdThresh = 0.03

    mutating func push(gyroNorm: Double, specificForce: SIMD3<Double>) -> Bool {
        smoothX.append(specificForce.x)
        smoothY.append(specificForce.y)
        smoothZ.append(specificForce.z)
        if smoothX.count < smoothN { return false }
        if smoothX.count > smoothN {
            smoothX.removeFirst()
            smoothY.removeFirst()
            smoothZ.removeFirst()
        }
        let n = Double(smoothN)
        return pushWindow(
            gyroNorm: gyroNorm,
            ax: smoothX.reduce(0, +) / n,
            ay: smoothY.reduce(0, +) / n,
            az: smoothZ.reduce(0, +) / n
        )
    }

    private mutating func pushWindow(gyroNorm: Double, ax: Double, ay: Double, az: Double) -> Bool {
        if gyro.count == capacity {
            gyro.removeFirst()
            self.ax.removeFirst()
            self.ay.removeFirst()
            self.az.removeFirst()
        }
        gyro.append(gyroNorm)
        self.ax.append(ax)
        self.ay.append(ay)
        self.az.append(az)
        guard gyro.count == capacity else { return false }
        let gyroMean = gyro.reduce(0, +) / Double(capacity)
        let accelStd = max(populationStd(self.ax), populationStd(self.ay), populationStd(self.az))
        var meanNorm = 0.0
        for i in 0..<capacity {
            meanNorm += simd_length(SIMD3(self.ax[i], self.ay[i], self.az[i]))
        }
        meanNorm /= Double(capacity)
        let gravityError = abs(meanNorm - simd_length(IEKF.g))
        return gyroMean < 0.02 && accelStd < accStdThresh && gravityError < 0.5
    }
}

struct Mat {
    let rows: Int
    let cols: Int
    var a: [Double]

    init(_ rows: Int, _ cols: Int, _ values: [Double]? = nil) {
        self.rows = rows
        self.cols = cols
        if let values {
            precondition(values.count == rows * cols)
            self.a = values
        } else {
            self.a = [Double](repeating: 0, count: rows * cols)
        }
    }

    static func eye(_ n: Int) -> Mat {
        var m = Mat(n, n)
        for i in 0..<n { m[i, i] = 1 }
        return m
    }

    subscript(i: Int, j: Int) -> Double {
        get { a[i * cols + j] }
        set { a[i * cols + j] = newValue }
    }

    func transposed() -> Mat {
        var m = Mat(cols, rows)
        for i in 0..<rows {
            for j in 0..<cols {
                m[j, i] = self[i, j]
            }
        }
        return m
    }
}

func blit(_ src: Mat, into dst: inout Mat, row: Int, col: Int) {
    for i in 0..<src.rows {
        for j in 0..<src.cols {
            dst[row + i, col + j] = src[i, j]
        }
    }
}

func blitRows(_ src: Mat, startRow: Int, rowCount: Int, into dst: inout Mat, row: Int, col: Int) {
    for i in 0..<rowCount {
        for j in 0..<src.cols {
            dst[row + i, col + j] = src[startRow + i, j]
        }
    }
}

func rotx(_ t: Double) -> Mat {
    let c = cos(t)
    let s = sin(t)
    return Mat(3, 3, [1, 0, 0, 0, c, -s, 0, s, c])
}

func roty(_ t: Double) -> Mat {
    let c = cos(t)
    let s = sin(t)
    return Mat(3, 3, [c, 0, s, 0, 1, 0, -s, 0, c])
}

func rotz(_ t: Double) -> Mat {
    let c = cos(t)
    let s = sin(t)
    return Mat(3, 3, [c, -s, 0, s, c, 0, 0, 0, 1])
}

func fromRPY(roll: Double, pitch: Double, yaw: Double) -> Mat {
    rotz(yaw) * roty(pitch) * rotx(roll)
}

func toRPY(_ rot: Mat) -> (roll: Double, pitch: Double, yaw: Double) {
    let pitch = atan2(-rot[2, 0], (rot[0, 0] * rot[0, 0] + rot[1, 0] * rot[1, 0]).squareRoot())
    if isClose(pitch, .pi / 2) {
        return (atan2(rot[0, 1], rot[1, 1]), pitch, 0)
    }
    if isClose(pitch, -.pi / 2) {
        return (-atan2(rot[0, 1], rot[1, 1]), pitch, 0)
    }
    let sec = 1 / cos(pitch)
    return (
        atan2(rot[2, 1] * sec, rot[2, 2] * sec),
        pitch,
        atan2(rot[1, 0] * sec, rot[0, 0] * sec)
    )
}

func so3Log(_ dR: Mat) -> SIMD3<Double> {
    SIMD3(
        0.5 * (dR[2, 1] - dR[1, 2]),
        0.5 * (dR[0, 2] - dR[2, 0]),
        0.5 * (dR[1, 0] - dR[0, 1])
    )
}

func trace3(_ m: Mat) -> Double {
    m[0, 0] + m[1, 1] + m[2, 2]
}

func isClose(_ a: Double, _ b: Double) -> Bool {
    abs(a - b) <= 1e-8 + 1e-5 * abs(b)
}

func vstack(_ top: Mat, _ bottom: Mat) -> Mat {
    var m = Mat(top.rows + bottom.rows, top.cols)
    for i in 0..<top.rows {
        for j in 0..<top.cols { m[i, j] = top[i, j] }
    }
    for i in 0..<bottom.rows {
        for j in 0..<bottom.cols { m[top.rows + i, j] = bottom[i, j] }
    }
    return m
}

func blockDiag(_ a: Mat, _ b: Mat) -> Mat {
    var m = Mat(a.rows + b.rows, a.cols + b.cols)
    for i in 0..<a.rows {
        for j in 0..<a.cols { m[i, j] = a[i, j] }
    }
    for i in 0..<b.rows {
        for j in 0..<b.cols { m[a.rows + i, a.cols + j] = b[i, j] }
    }
    return m
}

func skew(_ x: SIMD3<Double>) -> Mat {
    Mat(3, 3, [
        0, -x.z, x.y,
        x.z, 0, -x.x,
        -x.y, x.x, 0
    ])
}

func so3exp(_ phi: SIMD3<Double>) -> Mat {
    let angle = simd_length(phi)
    if angle < 1e-8 {
        return Mat.eye(3) + skew(phi)
    }
    let axis = phi / angle
    let s = sin(angle)
    let c = cos(angle)
    return c * Mat.eye(3) + (1 - c) * outer(axis, axis) + s * skew(axis)
}

func sen3exp(_ xi: [Double]) -> (Rot: Mat, dv: SIMD3<Double>, dp: SIMD3<Double>) {
    let phi = SIMD3(xi[0], xi[1], xi[2])
    let angle = simd_length(phi)
    let J: Mat
    let rotation: Mat
    if angle < 1e-8 {
        let skewPhi = skew(phi)
        J = Mat.eye(3) + 0.5 * skewPhi
        rotation = Mat.eye(3) + skewPhi
    } else {
        let axis = phi / angle
        let skewAxis = skew(axis)
        let s = sin(angle)
        let c = cos(angle)
        let axisOuter = outer(axis, axis)
        J = (s / angle) * Mat.eye(3) + (1 - s / angle) * axisOuter + ((1 - c) / angle) * skewAxis
        rotation = c * Mat.eye(3) + (1 - c) * axisOuter + s * skewAxis
    }
    let dv = J * SIMD3(xi[3], xi[4], xi[5])
    let dp = J * SIMD3(xi[6], xi[7], xi[8])
    return (rotation, dv, dp)
}

func nearestRotation(_ A: Mat) -> Mat {
    var X = A
    for _ in 0..<6 {
        X = 0.5 * (X + invert3(X).transposed())
    }
    if det3(X) < 0 {
        X[0, 2] = -X[0, 2]
        X[1, 2] = -X[1, 2]
        X[2, 2] = -X[2, 2]
    }
    return X
}

func invert3(_ m: Mat) -> Mat {
    let a = m[0, 0], b = m[0, 1], c = m[0, 2]
    let d = m[1, 0], e = m[1, 1], f = m[1, 2]
    let g = m[2, 0], h = m[2, 1], i = m[2, 2]
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-14 { return m }
    let s = 1 / det
    return Mat(3, 3, [
        (e * i - f * h) * s, (c * h - b * i) * s, (b * f - c * e) * s,
        (f * g - d * i) * s, (a * i - c * g) * s, (c * d - a * f) * s,
        (d * h - e * g) * s, (b * g - a * h) * s, (a * e - b * d) * s
    ])
}

func det3(_ m: Mat) -> Double {
    let a = m[0, 0], b = m[0, 1], c = m[0, 2]
    let d = m[1, 0], e = m[1, 1], f = m[1, 2]
    let g = m[2, 0], h = m[2, 1], i = m[2, 2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
}

func solve(_ S: Mat, _ B: Mat) -> Mat? {
    let n = S.rows
    let k = B.cols
    var augmented = Mat(n, n + k)
    for i in 0..<n {
        for j in 0..<n { augmented[i, j] = S[i, j] }
        for j in 0..<k { augmented[i, n + j] = B[i, j] }
    }
    for col in 0..<n {
        var pivot = col
        var best = abs(augmented[col, col])
        if col + 1 < n {
            for row in (col + 1)..<n {
                let value = abs(augmented[row, col])
                if value > best {
                    best = value
                    pivot = row
                }
            }
        }
        if best < 1e-18 { return nil }
        if pivot != col {
            for j in col..<(n + k) {
                let tmp = augmented[col, j]
                augmented[col, j] = augmented[pivot, j]
                augmented[pivot, j] = tmp
            }
        }
        let diag = augmented[col, col]
        for j in col..<(n + k) { augmented[col, j] /= diag }
        for row in 0..<n where row != col {
            let factor = augmented[row, col]
            if factor == 0 { continue }
            for j in col..<(n + k) {
                augmented[row, j] -= factor * augmented[col, j]
            }
        }
    }
    var x = Mat(n, k)
    for i in 0..<n {
        for j in 0..<k { x[i, j] = augmented[i, n + j] }
    }
    return x
}

func outer(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> Mat {
    Mat(3, 3, [
        a.x * b.x, a.x * b.y, a.x * b.z,
        a.y * b.x, a.y * b.y, a.y * b.z,
        a.z * b.x, a.z * b.y, a.z * b.z
    ])
}

func populationStd(_ values: [Double]) -> Double {
    let n = Double(values.count)
    let mean = values.reduce(0, +) / n
    var sum = 0.0
    for value in values {
        let delta = value - mean
        sum += delta * delta
    }
    return (sum / n).squareRoot()
}

func *(lhs: Mat, rhs: Mat) -> Mat {
    precondition(lhs.cols == rhs.rows)
    var m = Mat(lhs.rows, rhs.cols)
    for i in 0..<lhs.rows {
        for k in 0..<lhs.cols {
            let value = lhs[i, k]
            if value == 0 { continue }
            for j in 0..<rhs.cols {
                m[i, j] += value * rhs[k, j]
            }
        }
    }
    return m
}

func *(lhs: Mat, rhs: SIMD3<Double>) -> SIMD3<Double> {
    precondition(lhs.rows == 3 && lhs.cols == 3)
    return SIMD3(
        lhs[0, 0] * rhs.x + lhs[0, 1] * rhs.y + lhs[0, 2] * rhs.z,
        lhs[1, 0] * rhs.x + lhs[1, 1] * rhs.y + lhs[1, 2] * rhs.z,
        lhs[2, 0] * rhs.x + lhs[2, 1] * rhs.y + lhs[2, 2] * rhs.z
    )
}

func +(lhs: Mat, rhs: Mat) -> Mat {
    precondition(lhs.rows == rhs.rows && lhs.cols == rhs.cols)
    var m = lhs
    for i in 0..<m.a.count { m.a[i] += rhs.a[i] }
    return m
}

func -(lhs: Mat, rhs: Mat) -> Mat {
    precondition(lhs.rows == rhs.rows && lhs.cols == rhs.cols)
    var m = lhs
    for i in 0..<m.a.count { m.a[i] -= rhs.a[i] }
    return m
}

prefix func -(m: Mat) -> Mat {
    var out = m
    for i in 0..<out.a.count { out.a[i] = -out.a[i] }
    return out
}

func *(lhs: Double, rhs: Mat) -> Mat {
    var m = rhs
    for i in 0..<m.a.count { m.a[i] *= lhs }
    return m
}
