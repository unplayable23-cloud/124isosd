import Foundation
import MLX
import MLXEmbedders
import MLXLMCommon
import MLXLMTransformers  // TransformersLoader — MLXEmbedders has no default loader

// MARK: - MLXTextEmbedder
//
// Real model-based embeddings for POST /v1/embeddings, from whichever MLX
// embedding model is currently selected. `OnDeviceEmbedder` (Apple's
// NLEmbedding) stays as the fallback for when no embedding model is staged.
//
// There is no new setting and no model-type sniffing: the caller hands over
// the active model's staged directory and `EmbedderModelFactory` is itself the
// test. An LLM directory, an unsupported architecture or half-downloaded
// weights all surface as a thrown error, which maps to nil and sends the
// caller to the NLEmbedding path.
//
// Architectures the pinned mlx-swift-lm 3.31.4 can load: bert, roberta,
// xlm-roberta, distilbert, nomic_bert, qwen3, lfm2, gemma3/gemma3_text/gemma3n.
// `embedding_gemma2` (EmbeddingGemma 2) is NOT among them — see the
// MLXEmbedders note in project.yml for why it cannot be reached yet.
//
// Vectors are mean/CLS-pooled per the model's own `1_Pooling/config.json` and
// L2-normalized, matching OnDeviceEmbedder's contract so cosine similarity is
// a dot product either way.

actor MLXTextEmbedder {

    static let shared = MLXTextEmbedder()

    /// One forward pass per chunk. The whole batch is padded to its longest
    /// member, so a single 256-input request from a vector store would build
    /// one very wide array and can exhaust an iPad's Metal budget. 16 keeps
    /// peak allocation bounded while still amortizing the per-call overhead.
    private static let chunkSize = 16

    private var container: EmbedderModelContainer?
    private var loadedDirectory: URL?
    /// Directories already proven not to be loadable embedders. Without this,
    /// every request against a chat model would re-attempt a full weight load
    /// before falling back.
    private var rejectedDirectories: Set<URL> = []

    /// Dimensionality of the loaded model, or nil when nothing is loaded.
    /// Only valid after a successful ``embed(_:directory:)``.
    private(set) var dimension: Int?

    /// Embeds `texts` with the MLX embedding model staged at `directory`.
    ///
    /// - Parameter useGPU: pass false when the app is not foregrounded. iOS
    ///   suspends GPU access for background apps, and a Metal command buffer
    ///   submitted across that boundary lands in `Error` status — the SIGABRT
    ///   path `MLXGenerationGate` exists to prevent. Running the forward pass
    ///   on MLX's CPU device keeps the server answering while minimized
    ///   without ever submitting Metal work.
    /// - Returns: one L2-normalized vector per input, in input order, or nil
    ///   when `directory` is not an embedding model this build can load.
    func embed(_ texts: [String], directory: URL, useGPU: Bool) async -> [[Float]]? {
        guard !texts.isEmpty else { return [] }
        guard !rejectedDirectories.contains(directory) else { return nil }

        guard let container = await resolveContainer(for: directory) else { return nil }

        var vectors: [[Float]] = []
        vectors.reserveCapacity(texts.count)
        for chunk in stride(from: 0, to: texts.count, by: Self.chunkSize) {
            let slice = Array(texts[chunk ..< min(chunk + Self.chunkSize, texts.count)])
            guard let embedded = await Self.embedChunk(slice, in: container, useGPU: useGPU)
            else { return nil }
            vectors.append(contentsOf: embedded)
        }
        dimension = vectors.first?.count
        return vectors
    }

    /// Loads — or reuses — the container for `directory`.
    private func resolveContainer(for directory: URL) async -> EmbedderModelContainer? {
        if let container, loadedDirectory == directory { return container }
        // A different model was selected: drop the old weights before loading
        // new ones, so the two never sit in memory together.
        container = nil
        loadedDirectory = nil
        dimension = nil
        do {
            let loaded = try await EmbedderModelFactory.shared.loadContainer(
                from: directory,
                using: TransformersLoader()
            )
            container = loaded
            loadedDirectory = directory
            return loaded
        } catch {
            rejectedDirectories.insert(directory)
            return nil
        }
    }

    /// One padded forward pass. Mirrors the MLXEmbedders 3.31.4 README.
    private static func embedChunk(
        _ texts: [String],
        in container: EmbedderModelContainer,
        useGPU: Bool
    ) async -> [[Float]]? {
        await container.perform { context in
            Device.withDefaultDevice(Device(useGPU ? .gpu : .cpu)) {
                let ids = texts.map {
                    context.tokenizer.encode(text: $0, addSpecialTokens: true)
                }
                let pad = context.tokenizer.eosTokenId ?? 0
                // Floor of 16 matches the README: some ported encoders assume a
                // minimum sequence length.
                let width = ids.reduce(into: 16) { $0 = max($0, $1.count) }
                let padded = stacked(
                    ids.map {
                        MLXArray($0 + Array(repeating: pad, count: width - $0.count))
                    })
                let output = context.model(
                    padded,
                    positionIds: nil,
                    tokenTypeIds: MLXArray.zeros(like: padded),
                    attentionMask: padded .!= pad
                )
                let pooled = context.pooling(output, normalize: true, applyLayerNorm: true)
                pooled.eval()
                return pooled.map { $0.asArray(Float.self) }
            }
        }
    }
}
