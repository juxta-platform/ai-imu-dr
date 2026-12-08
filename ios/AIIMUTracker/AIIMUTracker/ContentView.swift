import CoreLocation
import MapKit
import SwiftUI

struct ContentView: View {
    @StateObject private var tracker = MotionTracker()
    @State private var preset = MountPreset.windshield

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            plot
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            stats
            mountSection
            controls
        }
        .padding()
        .background(Color.black.ignoresSafeArea())
        .preferredColorScheme(.dark)
        .onAppear {
            tracker.prepare()
        }
        .onChange(of: preset) { _, newPreset in
            tracker.use(mount: newPreset)
        }
        .onDisappear {
            tracker.shutdown()
        }
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline) {
            VStack(alignment: .leading, spacing: 2) {
                Text("Track")
                    .font(.title2.weight(.semibold))
                Text(statusLine)
                    .font(.caption)
                    .foregroundStyle(tracker.sensorError == nil ? Color.secondary : Color.red)
            }
            Spacer()
            status
        }
    }

    private var status: some View {
        let stopped = tracker.stationary || tracker.speed < 0.2
        let title = tracker.running ? (stopped ? "Stopped" : "Moving") : "Idle"
        let color: Color = tracker.running ? (stopped ? .orange : .green) : .gray
        return Text(title)
            .font(.caption.weight(.semibold))
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(color.opacity(0.2), in: Capsule())
            .foregroundStyle(color)
    }

    private var statusLine: String {
        if let sensorError = tracker.sensorError { return sensorError }
        if tracker.waitingForGPS { return "Waiting for GPS to place the track" }
        if let roadNote = tracker.roadNote { return roadNote }
        if !tracker.northUp { return "Heading is relative, so the line may not follow the streets" }
        if !tracker.roadCoordinates.isEmpty { return "Orange is the Kalman track. Blue follows the roads." }
        return "IEKF line on the street map"
    }

    private var plot: some View {
        ZStack {
            StreetMap(
                coordinates: tracker.coordinates,
                roadCoordinates: tracker.roadCoordinates,
                origin: tracker.origin,
                mapCenter: tracker.mapCenter
            )
            if tracker.path.isEmpty && tracker.sensorError == nil {
                Text("Mount the phone rigidly in the car, then start while stopped.")
                    .font(.callout)
                    .multilineTextAlignment(.center)
                    .padding(12)
                    .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
                    .padding(24)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 16))
    }

    private var stats: some View {
        HStack {
            stat("Speed", String(format: "%.1f m/s", tracker.speed))
            stat("Distance", distanceText)
            stat("Up", String(format: "%.1f m", tracker.altitude))
        }
    }

    private var distanceText: String {
        tracker.distance < 1000
            ? String(format: "%.0f m", tracker.distance)
            : String(format: "%.2f km", tracker.distance / 1000)
    }

    private func stat(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.title3.monospacedDigit().weight(.medium))
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var mountSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            Picker("Mount", selection: $preset) {
                ForEach(MountPreset.allCases) { mount in
                    Text(mount.title).tag(mount)
                }
            }
            .pickerStyle(.menu)
            .disabled(tracker.running || !tracker.path.isEmpty || !tracker.roadCoordinates.isEmpty)
            Text(preset.detail)
                .font(.caption)
                .foregroundStyle(.secondary)
            Toggle("GPS", isOn: Binding(
                get: { tracker.useGPS },
                set: { tracker.setUseGPS($0) }
            ))
            if tracker.useGPS {
                Text(gpsDetail)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Toggle("Magnetometer", isOn: Binding(
                get: { tracker.useMag },
                set: { tracker.setUseMag($0) }
            ))
        }
    }

    private var gpsDetail: String {
        if tracker.gpsSpawnCount > 0 {
            return "GPS weight, once a minute. If the accuracy circle is empty, new particles go on the centreline inside it. Spawned \(tracker.gpsSpawnCount) times."
        }
        return "GPS weight, once a minute. If the accuracy circle is empty, new particles go on the centreline inside it."
    }

    private var controls: some View {
        VStack(spacing: 8) {
            HStack(spacing: 12) {
                if tracker.running {
                    Button("Stop") { tracker.stop() }
                        .buttonStyle(.borderedProminent)
                        .tint(.orange)
                } else {
                    Button("Start") { tracker.start() }
                        .buttonStyle(.borderedProminent)
                }
                Button("Reset") { tracker.reset() }
                    .buttonStyle(.bordered)
            }
            recording
        }
        .frame(maxWidth: .infinity)
    }

    @ViewBuilder
    private var recording: some View {
        if tracker.running {
            Text("Recording \(sampleCountText)")
                .font(.caption)
                .foregroundStyle(.secondary)
        } else if let url = tracker.recordingURL, tracker.recordedSamples > 0 {
            ShareLink(item: url, preview: SharePreview(url.lastPathComponent)) {
                Label("Share CSV", systemImage: "square.and.arrow.up")
            }
            .buttonStyle(.bordered)
            Text(url.lastPathComponent)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
    }

    private var sampleCountText: String {
        let count = tracker.recordedSamples
        if count == 1 { return "1 sample" }
        return "\(count.formatted()) samples"
    }
}

struct StreetMap: View {
    var coordinates: [CLLocationCoordinate2D]
    var roadCoordinates: [CLLocationCoordinate2D]
    var origin: CLLocationCoordinate2D?
    var mapCenter: CLLocationCoordinate2D?

    @State private var position: MapCameraPosition = .automatic
    @State private var follow = true
    @State private var ignoreCameraChange = false
    @State private var acceptedCamera = false
    @State private var fittedSpan = 0.0

    var body: some View {
        Map(position: $position) {
            if coordinates.count >= 2 {
                MapPolyline(coordinates: coordinates)
                    .stroke(Color(red: 0.98, green: 0.62, blue: 0.15), lineWidth: 5)
            }
            if roadCoordinates.count >= 2 {
                MapPolyline(coordinates: roadCoordinates)
                    .stroke(Color(red: 0.25, green: 0.55, blue: 0.95), lineWidth: 5)
            }
            if let origin {
                Annotation("Start", coordinate: origin) {
                    Circle()
                        .fill(.green)
                        .frame(width: 10, height: 10)
                }
            }
            if let last = coordinates.last {
                Annotation("Kalman", coordinate: last) {
                    Circle()
                        .fill(Color(red: 0.98, green: 0.62, blue: 0.15))
                        .frame(width: 14, height: 14)
                }
            }
            if let roadNow = roadCoordinates.last {
                Annotation("Road", coordinate: roadNow) {
                    Circle()
                        .fill(Color(red: 0.25, green: 0.55, blue: 0.95))
                        .frame(width: 14, height: 14)
                }
            }
        }
        .mapStyle(.standard(elevation: .flat))
        .mapControls {
            MapCompass()
        }
        .overlay(alignment: .bottomTrailing) {
            Button {
                follow.toggle()
                if follow { showTrack(force: true) }
            } label: {
                Image(systemName: follow ? "location.fill" : "location")
                    .padding(10)
                    .background(.ultraThinMaterial, in: Circle())
            }
            .padding(10)
        }
        .onChange(of: coordinates.count) { _, count in
            if count == 0 && roadCoordinates.isEmpty { fittedSpan = 0 }
            guard follow else { return }
            showTrack(force: false)
        }
        .onChange(of: roadCoordinates.count) { _, count in
            if count == 0 && coordinates.isEmpty { fittedSpan = 0 }
            guard follow else { return }
            showTrack(force: false)
        }
        .onChange(of: mapCenter?.latitude) { _, _ in
            guard coordinates.isEmpty, let mapCenter else { return }
            move(to: mapCenter, meters: 400)
        }
        .onMapCameraChange(frequency: .onEnd) { _ in
            if ignoreCameraChange {
                ignoreCameraChange = false
                return
            }
            if !acceptedCamera {
                acceptedCamera = true
                return
            }
            follow = false
        }
    }

    private func showTrack(force: Bool) {
        let drawn = coordinates + roadCoordinates
        guard !drawn.isEmpty else {
            if let mapCenter { move(to: mapCenter, meters: 400) }
            return
        }
        var minLat = drawn[0].latitude
        var maxLat = minLat
        var minLon = drawn[0].longitude
        var maxLon = minLon
        for coordinate in drawn {
            minLat = min(minLat, coordinate.latitude)
            maxLat = max(maxLat, coordinate.latitude)
            minLon = min(minLon, coordinate.longitude)
            maxLon = max(maxLon, coordinate.longitude)
        }
        let span = MKCoordinateSpan(
            latitudeDelta: max((maxLat - minLat) * 1.6, 0.004),
            longitudeDelta: max((maxLon - minLon) * 1.6, 0.004)
        )
        let needed = max(span.latitudeDelta, span.longitudeDelta)
        guard force || needed > fittedSpan * 1.15 else { return }
        fittedSpan = needed
        let center = CLLocationCoordinate2D(
            latitude: (minLat + maxLat) / 2,
            longitude: (minLon + maxLon) / 2
        )
        ignoreCameraChange = true
        position = .region(MKCoordinateRegion(center: center, span: span))
    }

    private func move(to center: CLLocationCoordinate2D, meters: CLLocationDistance) {
        ignoreCameraChange = true
        position = .region(MKCoordinateRegion(center: center, latitudinalMeters: meters, longitudinalMeters: meters))
    }
}
