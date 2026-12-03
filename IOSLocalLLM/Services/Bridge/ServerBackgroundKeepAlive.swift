import AVFoundation
import Foundation
import UIKit

// MARK: - ServerBackgroundKeepAlive
//
// Keeps the process alive while the local API server is listening, so it keeps
// answering requests after the app is minimized.
//
// iOS suspends a backgrounded app within seconds unless it holds a background
// mode, and there is no "network server" mode. `processing` is scheduled rather
// than continuous, and a `beginBackgroundTask` assertion expires in about 30
// seconds (LifecycleController already uses one, for bounded cleanup only).
// `audio` is the only mode that fits an always-on listener, so the app plays
// silence for as long as the server runs.
//
// Starting the server therefore pauses other audio on the device. That is not
// a style choice: a `.mixWithOthers` session was tried first and iOS suspended
// the app regardless, closing the listener within seconds of backgrounding.
//
// Under LiveContainer the guest's Info.plist is NOT merged into the host's, so
// the `UIBackgroundModes` entry added for this is inert there — what makes it
// work is that LiveContainer's own bundle already declares `audio`. The entry
// still matters for a direct Sideloadly install.
//
// This is not an App Store pattern: Apple rejects `audio` without audible
// content. It is available here only because the build is sideloaded.

@MainActor
final class ServerBackgroundKeepAlive {

    static let shared = ServerBackgroundKeepAlive()

    private var player: AVAudioPlayer?

    private init() {}

    /// Call with the server's own running state. Idempotent.
    func setRunning(_ running: Bool) {
        if running { start() } else { stop() }
    }

    private func start() {
        guard player == nil else { return }
        do {
            // No `.mixWithOthers`: it was tried first, to leave the user's
            // music playing, and iOS suspended the app anyway -- the server's
            // port was closed within seconds of backgrounding while the device
            // itself stayed reachable. Non-primary audio is not a strong enough
            // reason for iOS to keep a process alive, so this session has to
            // claim audio outright. The cost is that starting the server pauses
            // whatever else is playing.
            try AVAudioSession.sharedInstance().setCategory(.playback, mode: .default)
            try AVAudioSession.sharedInstance().setActive(true, options: [])

            let newPlayer = try AVAudioPlayer(data: Self.silentWAV())
            newPlayer.numberOfLoops = -1
            // Full volume on purpose. The samples are silence, so nothing is
            // audible either way, and `volume = 0` risks iOS treating the
            // player as not really producing output -- which would defeat the
            // whole point of holding the session.
            newPlayer.volume = 1.0
            newPlayer.play()
            player = newPlayer
            RuntimeLogCenter.emit(
                "Background keep-alive active · server will answer while minimized",
                subsystem: "server"
            )
        } catch {
            // A keep-alive failure must never take the server down: it just
            // means iOS will suspend us on backgrounding, as it did before.
            RuntimeLogCenter.emit(
                "Background keep-alive unavailable: \(error.localizedDescription)",
                level: .warning,
                subsystem: "server"
            )
            player = nil
        }
    }

    private func stop() {
        guard player != nil else { return }
        player?.stop()
        player = nil
        // Deactivating hands audio focus back; failure here is not actionable.
        try? AVAudioSession.sharedInstance().setActive(false, options: [])
        RuntimeLogCenter.emit("Background keep-alive stopped", subsystem: "server")
    }

    /// One second of 8 kHz 8-bit mono silence, as a WAV in memory.
    ///
    /// Built in code rather than shipped as an asset so there is no resource to
    /// add to the target and no chance of it being stripped from the bundle.
    private static func silentWAV() -> Data {
        let sampleRate: UInt32 = 8000
        let sampleCount = Int(sampleRate)
        var data = Data()

        func append(_ string: String) { data.append(contentsOf: Array(string.utf8)) }
        func append32(_ value: UInt32) {
            withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
        }
        func append16(_ value: UInt16) {
            withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
        }

        append("RIFF")
        append32(UInt32(36 + sampleCount))  // file size - 8
        append("WAVE")
        append("fmt ")
        append32(16)  // PCM header size
        append16(1)  // PCM
        append16(1)  // mono
        append32(sampleRate)
        append32(sampleRate)  // byte rate == sampleRate for 8-bit mono
        append16(1)  // block align
        append16(8)  // bits per sample
        append("data")
        append32(UInt32(sampleCount))
        // 8-bit PCM is unsigned: silence is 128, not 0.
        data.append(Data(repeating: 128, count: sampleCount))
        return data
    }
}
