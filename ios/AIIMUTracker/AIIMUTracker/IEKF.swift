import simd

// Invariant extended Kalman filter from src/utils_numpy_filter.py, with the
// KITTIParameters covariances used by main_iphone.py. Measurement noise is the
// constant lateral/up pair. There is no learned covariance network.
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
    var stationary = false

    static let g = SIMD3<Double>(0, 0, -9.80655)
    // Same fixed measurement noise as run_kf_pf.py: lateral 0.1, vertical 1.0.
    static let covLat = 0.1
    static let covUp = 1.0
    static let zuptCov = 1e-2
    // During a stop, the gyro reading is the gyro bias. 0.03 rad/s matches the current default.
    static let zaruStd = 0.03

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

    mutating func step(gyro: SIMD3<Double>, specificForce: SIMD3<Double>, dt: Double) {
        propagate(gyro: gyro, specificForce: specificForce, dt: dt)
        stationary = zuptWindow.push(gyroNorm: simd_length(gyro), specificForce: specificForce)
        update(gyro: gyro, stationary: stationary)
        stepIndex += 1
        if stepIndex % 100 == 0 {
            Rot = nearestRotation(Rot)
        }
        if stepIndex % 1000 == 0 {
            RotCI = nearestRotation(RotCI)
        }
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

    mutating func update(gyro: SIMD3<Double>, stationary: Bool) {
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
            let r = Mat(6, 1, [-vBody.x, -vBody.y, -vBody.z, omega.x, omega.y, omega.z])
            var R = Mat(6, 6)
            R[0, 0] = Self.zuptCov
            R[1, 1] = Self.zuptCov
            R[2, 2] = Self.zuptCov
            let zaruVar = Self.zaruStd * Self.zaruStd
            R[3, 3] = zaruVar
            R[4, 4] = zaruVar
            R[5, 5] = zaruVar
            stateAndCovUpdate(H: H, r: r, R: R)
        } else {
            var H = Mat(2, 21)
            blitRows(rotBody.transposed(), startRow: 1, rowCount: 2, into: &H, row: 0, col: 3)
            blitRows(HvImu, startRow: 1, rowCount: 2, into: &H, row: 0, col: 15)
            blitRows(Htci, startRow: 1, rowCount: 2, into: &H, row: 0, col: 9)
            blitRows(-Omega, startRow: 1, rowCount: 2, into: &H, row: 0, col: 18)
            let r = Mat(2, 1, [-vBody.y, -vBody.z])
            var R = Mat(2, 2)
            R[0, 0] = Self.covLat
            R[1, 1] = Self.covUp
            stateAndCovUpdate(H: H, r: r, R: R)
        }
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

struct ZUPTWindow {
    private var gyro = [Double]()
    private var ax = [Double]()
    private var ay = [Double]()
    private var az = [Double]()
    // 2 s at the 100 Hz sample rate used by the phone. Matches --zupt-window 2.
    private let capacity = 200

    mutating func push(gyroNorm: Double, specificForce: SIMD3<Double>) -> Bool {
        if gyro.count == capacity {
            gyro.removeFirst()
            ax.removeFirst()
            ay.removeFirst()
            az.removeFirst()
        }
        gyro.append(gyroNorm)
        ax.append(specificForce.x)
        ay.append(specificForce.y)
        az.append(specificForce.z)
        guard gyro.count == capacity else { return false }
        let gyroMean = gyro.reduce(0, +) / Double(capacity)
        let accelStd = max(populationStd(ax), populationStd(ay), populationStd(az))
        var meanNorm = 0.0
        for i in 0..<capacity {
            meanNorm += simd_length(SIMD3(ax[i], ay[i], az[i]))
        }
        meanNorm /= Double(capacity)
        let gravityError = abs(meanNorm - simd_length(IEKF.g))
        return gyroMean < 0.02 && accelStd < 0.10 && gravityError < 0.5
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
