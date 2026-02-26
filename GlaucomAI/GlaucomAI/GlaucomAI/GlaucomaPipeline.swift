import Foundation
import CoreML
import UIKit

final class GlaucomaPipeline {

    private let cupModel: CupSegmentation
    private let discModel: DiscSegmentation
    
    // Tune these based on validation
    private let cupThresh: Float = 0.5
    private let discThresh: Float = 0.5

    init() throws {
        // Use .init(configuration:) so you can set compute units
        let config = MLModelConfiguration()
        config.computeUnits = .all  // .cpuAndNeuralEngine is also common

        cupModel = try CupSegmentation(configuration: config)
        discModel = try DiscSegmentation(configuration: config)
    }

    /// Main entry: returns vCDR and (optional) masks for overlay/debug
    func run(on uiImage: UIImage) throws -> (vcdr: Double?, cupMask: [[Bool]], discMask: [[Bool]]) {

        // 1) Resize to 256x256 (must match export)
        guard let resized = uiImage.resizedToSquare(256),
              let pixelBuffer = resized.toCVPixelBuffer()
        else {
            throw NSError(domain: "GlaucomaPipeline", code: 1, userInfo: [NSLocalizedDescriptionKey: "Image preprocess failed"])
        }

        // 2) Run cup model
        let cupOut = try cupModel.prediction(image: pixelBuffer)
        let cupMask = try Self.multiArrayToMask(cupOut.var_0, threshold: cupThresh)

        // 3) Run disc model
        let discOut = try discModel.prediction(image: pixelBuffer)
        let discMask = try Self.multiArrayToMask(discOut.var_0, threshold: discThresh)

        // 4) Compute vCDR
        let vcdrVal = Self.computeVCDR(cupMask: cupMask, discMask: discMask)

        return (vcdrVal, cupMask, discMask)
    }
}

// MARK: - Mask + vCDR math
extension GlaucomaPipeline {

    /// Converts MLMultiArray (expected shape ~ [1,1,256,256] or [1,256,256]) into Bool mask.
    static func multiArrayToMask(_ arr: MLMultiArray, threshold: Float) throws -> [[Bool]] {
        // Flatten indexing carefully. We'll support common shapes:
        // [1,1,H,W], [1,H,W], or [H,W]

        let shape = arr.shape.map { $0.intValue }
        let h: Int
        let w: Int

        if shape.count == 4 {
            // [N,C,H,W]
            h = shape[2]; w = shape[3]
        } else if shape.count == 3 {
            // [C,H,W] or [N,H,W]
            h = shape[1]; w = shape[2]
        } else if shape.count == 2 {
            h = shape[0]; w = shape[1]
        } else {
            throw NSError(domain: "GlaucomaPipeline", code: 2, userInfo: [NSLocalizedDescriptionKey: "Unexpected output shape: \(shape)"])
        }

        var mask = Array(repeating: Array(repeating: false, count: w), count: h)

        // Use pointer access for speed
        let ptr = UnsafeMutablePointer<Float32>(OpaquePointer(arr.dataPointer))

        func index(_ y: Int, _ x: Int) -> Int {
            // We only handle single-channel outputs.
            // Map to last two dims.
            if shape.count == 4 {
                // [1,1,H,W]
                return ((0 * shape[1] + 0) * h + y) * w + x
            } else if shape.count == 3 {
                // assume [1,H,W] or [C,H,W] with C=1
                return (0 * h + y) * w + x
            } else {
                // [H,W]
                return y * w + x
            }
        }

        for y in 0..<h {
            for x in 0..<w {
                let v = ptr[index(y, x)]
                mask[y][x] = v > threshold
            }
        }
        return mask
    }

    static func verticalDiameter(mask: [[Bool]]) -> Int? {
        let h = mask.count
        guard h > 0 else { return nil }

        var first: Int? = nil
        var last: Int? = nil

        for y in 0..<h {
            if mask[y].contains(true) {
                if first == nil { first = y }
                last = y
            }
        }

        guard let f = first, let l = last else { return nil }
        return l - f + 1
    }

    static func computeVCDR(cupMask: [[Bool]], discMask: [[Bool]]) -> Double? {
        let h = cupMask.count
        guard h > 0 else { return nil }
        let w = cupMask[0].count

        // enforce cup inside disc
        var clippedCup = cupMask
        for y in 0..<h {
            for x in 0..<w {
                clippedCup[y][x] = cupMask[y][x] && discMask[y][x]
            }
        }

        guard let cupD = verticalDiameter(mask: clippedCup),
              let discD = verticalDiameter(mask: discMask),
              discD > 0 else { return nil }

        return Double(cupD) / Double(discD)
    }
}

// MARK: - UIImage helpers
private extension UIImage {

    func resizedToSquare(_ size: Int) -> UIImage? {
        let target = CGSize(width: size, height: size)
        UIGraphicsBeginImageContextWithOptions(target, true, 1.0)
        defer { UIGraphicsEndImageContext() }

        // simple “scale to fill”
        self.draw(in: CGRect(origin: .zero, size: target))
        return UIGraphicsGetImageFromCurrentImageContext()
    }

    func toCVPixelBuffer() -> CVPixelBuffer? {
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
        ]

        var pb: CVPixelBuffer?
        let w = Int(self.size.width)
        let h = Int(self.size.height)

        CVPixelBufferCreate(kCFAllocatorDefault, w, h,
                            kCVPixelFormatType_32BGRA,
                            attrs as CFDictionary, &pb)
        guard let pixelBuffer = pb else { return nil }

        CVPixelBufferLockBaseAddress(pixelBuffer, [])
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }

        guard let context = CGContext(
            data: CVPixelBufferGetBaseAddress(pixelBuffer),
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(pixelBuffer),
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
        ) else { return nil }

        guard let cgImage = self.cgImage else { return nil }
        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))

        return pixelBuffer
    }
}

// do {
//     let pipeline = try GlaucomaPipeline()
//     let result = try pipeline.run(on: image)
//     print("vCDR:", result.vcdr as Any)
// } catch {
//     print("Error:", error)
// }
