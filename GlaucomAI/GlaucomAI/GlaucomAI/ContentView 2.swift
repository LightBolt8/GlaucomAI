//
//  ContentView.swift
//  GlaucomAI
//
//  Self-contained: ImagePicker + preprocessing + CDR logic + main view.
//  Uses CupUNet.mlpackage and DiscUNet.mlpackage (generated types: CupUNet, DiscUNet).
//

import SwiftUI
import UIKit
import CoreML

// MARK: - Image Picker

struct ImagePicker: UIViewControllerRepresentable {
    @Environment(\.dismiss) private var dismiss
    @Binding var image: UIImage?

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.delegate = context.coordinator
        picker.sourceType = .photoLibrary
        return picker
    }

    func updateUIViewController(_ uiViewController: UIImagePickerController, context: Context) {}

    class Coordinator: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        let parent: ImagePicker
        init(_ parent: ImagePicker) { self.parent = parent }

        func imagePickerController(_ picker: UIImagePickerController, didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
            parent.image = info[.originalImage] as? UIImage
            parent.dismiss()
        }

        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) {
            parent.dismiss()
        }
    }
}

// MARK: - Image Preprocessor (train.py-style: LongestMaxSize 256, Pad, CLAHE, R,G,0)

private enum PreprocessConstants {
    static let maxSize = 256
    static let targetSize = 256
    static let claheClipLimit: Float = 1.5
    static let claheTileRows = 8
    static let claheTileCols = 8
}

enum ImagePreprocessor {
    static func preprocessForModel(_ image: UIImage) -> CVPixelBuffer? {
        guard let cgImage = image.cgImage else { return nil }
        let (pw, ph) = (PreprocessConstants.targetSize, PreprocessConstants.targetSize)
        let longest = max(cgImage.width, cgImage.height)
        let scale = longest > 0 ? Float(PreprocessConstants.maxSize) / Float(longest) : 1
        let sw = Int(round(Float(cgImage.width) * scale))
        let sh = Int(round(Float(cgImage.height) * scale))
        let padL = (pw - sw) / 2
        let padT = (ph - sh) / 2

        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        let renderer = UIGraphicsImageRenderer(size: CGSize(width: pw, height: ph), format: format)
        let resized = renderer.image { ctx in
            UIColor.black.setFill()
            ctx.fill(CGRect(x: 0, y: 0, width: pw, height: ph))
            ctx.cgContext.draw(cgImage, in: CGRect(x: padL, y: padT, width: sw, height: sh))
        }
        guard let resizedCG = resized.cgImage else { return nil }

        let w = resizedCG.width, h = resizedCG.height
        let bpp = 4, bpr = w * bpp
        var rgb = [UInt8](repeating: 0, count: w * h * bpp)
        guard let ctx = CGContext(data: &rgb, width: w, height: h, bitsPerComponent: 8, bytesPerRow: bpr, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
        ctx.draw(resizedCG, in: CGRect(x: 0, y: 0, width: w, height: h))

        var rPlane = [UInt8](repeating: 0, count: w * h)
        var gPlane = [UInt8](repeating: 0, count: w * h)
        for i in 0..<(w * h) {
            rPlane[i] = rgb[i * 4]
            gPlane[i] = rgb[i * 4 + 1]
        }
        applyCLAHE(to: &rPlane, width: w, height: h)
        applyCLAHE(to: &gPlane, width: w, height: h)

        var out: CVPixelBuffer?
        let attrs: [String: Any] = [kCVPixelBufferCGImageCompatibilityKey as String: true, kCVPixelBufferCGBitmapContextCompatibilityKey as String: true]
        guard CVPixelBufferCreate(kCFAllocatorDefault, pw, ph, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &out) == kCVReturnSuccess,
              let buf = out else { return nil }
        CVPixelBufferLockBaseAddress(buf, [])
        defer { CVPixelBufferUnlockBaseAddress(buf, []) }
        guard let base = CVPixelBufferGetBaseAddress(buf) else { return nil }
        let rowBytes = CVPixelBufferGetBytesPerRow(buf)
        for y in 0..<ph {
            let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: UInt8.self)
            for x in 0..<pw {
                let i = y * pw + x
                row[x * 4 + 0] = 0
                row[x * 4 + 1] = gPlane[i]
                row[x * 4 + 2] = rPlane[i]
                row[x * 4 + 3] = 255
            }
        }
        return buf
    }
}

private func applyCLAHE(to gray: inout [UInt8], width: Int, height: Int) {
    let tr = PreprocessConstants.claheTileRows, tc = PreprocessConstants.claheTileCols
    let clipLimit = PreprocessConstants.claheClipLimit
    let tileH = (height + tr - 1) / tr
    let tileW = (width + tc - 1) / tc
    var tileLUTs = [[UInt8]](repeating: [UInt8](repeating: 0, count: 256), count: tr * tc)

    for ty in 0..<tr {
        for tx in 0..<tc {
            var hist = [Int](repeating: 0, count: 256)
            let y0 = ty * tileH, x0 = tx * tileW
            let y1 = min(y0 + tileH, height), x1 = min(x0 + tileW, width)
            for y in y0..<y1 { for x in x0..<x1 { hist[Int(gray[y * width + x])] += 1 } }
            let total = (y1 - y0) * (x1 - x0)
            let limit = Int(Float(total) * clipLimit / 256)
            var excess = 0
            for i in 0..<256 {
                if hist[i] > limit { excess += hist[i] - limit; hist[i] = limit }
            }
            for _ in 0..<excess {
                var mi = 0
                for i in 1..<256 where hist[i] < hist[mi] { mi = i }
                hist[mi] += 1
            }
            var sum = 0
            for i in 0..<256 {
                sum += hist[i]
                tileLUTs[ty * tc + tx][i] = total > 0 ? UInt8(min(255, 255 * sum / total)) : UInt8(i)
            }
        }
    }

    for y in 0..<height {
        for x in 0..<width {
            let fy = Float(y) / Float(tileH), fx = Float(x) / Float(tileW)
            let ty0 = min(Int(fy.rounded(.down)), tr - 1), tx0 = min(Int(fx.rounded(.down)), tc - 1)
            let ty1 = min(ty0 + 1, tr - 1), tx1 = min(tx0 + 1, tc - 1)
            let wy = fy - Float(ty0), wx = fx - Float(tx0)
            let v = Int(gray[y * width + x])
            let v0 = Int(tileLUTs[ty0 * tc + tx0][v]), v1 = Int(tileLUTs[ty0 * tc + tx1][v])
            let v2 = Int(tileLUTs[ty1 * tc + tx0][v]), v3 = Int(tileLUTs[ty1 * tc + tx1][v])
            let interp = (1 - wy) * (1 - wx) * Float(v0) + (1 - wy) * wx * Float(v1) + wy * (1 - wx) * Float(v2) + wy * wx * Float(v3)
            gray[y * width + x] = UInt8(min(255, max(0, Int(interp.rounded()))))
        }
    }
}

// CDRCalculator is in CDRCalculator.swift (do not redefine here or you get "Invalid redeclaration").

// MARK: - Main View

struct ContentView: View {
    @State private var selectedImage: UIImage?
    @State private var resultImage: UIImage?
    @State private var cdrValue: Double?
    @State private var showPicker = false
    @State private var errorMessage: String?
    @State private var cupModel: CupUNet?
    @State private var discModel: DiscUNet?

    private let maskThreshold: Float = 0.5

    var body: some View {
        ScrollView {
            VStack(spacing: 24) {
                Text("GlaucomAI")
                    .font(.largeTitle)
                    .bold()

                Group {
                    if let image = resultImage ?? selectedImage {
                        Image(uiImage: image)
                            .resizable()
                            .scaledToFit()
                            .frame(maxHeight: 320)
                            .cornerRadius(12)
                            .clipped()
                    } else {
                        RoundedRectangle(cornerRadius: 12)
                            .fill(Color.gray.opacity(0.2))
                            .frame(height: 240)
                            .overlay(Text("No image selected").foregroundColor(.secondary))
                    }
                }

                Button("Select fundus image") { showPicker = true }
                    .buttonStyle(.borderedProminent)

                if selectedImage != nil {
                    Button("Run CDR analysis") { runAnalysis() }
                        .buttonStyle(.bordered)
                }

                if let cdr = cdrValue {
                    VStack(spacing: 8) {
                        Text("Vertical CDR: \(String(format: "%.2f", cdr))")
                            .font(.title2)
                            .bold()
                        Text(cdr > 0.6 ? "⚠️ Elevated" : "✅ Within range")
                            .foregroundColor(cdr > 0.6 ? .red : .green)
                    }
                    .padding(.top, 8)
                }

                if let err = errorMessage {
                    Text(err)
                        .font(.caption)
                        .foregroundColor(.red)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal)
                }
            }
            .padding()
        }
        .sheet(isPresented: $showPicker) { ImagePicker(image: $selectedImage) }
        .onAppear(perform: loadModels)
    }

    private func loadModels() {
        let config = MLModelConfiguration()
        cupModel = try? CupUNet(configuration: config)
        discModel = try? DiscUNet(configuration: config)
        if cupModel == nil || discModel == nil {
            errorMessage = "Could not load CupUNet or DiscUNet. Ensure CupUNet.mlpackage and DiscUNet.mlpackage are in the app target."
        } else {
            errorMessage = nil
        }
    }

    private func runAnalysis() {
        errorMessage = nil
        cdrValue = nil
        guard let image = selectedImage else { return }
        guard let cup = cupModel, let disc = discModel else {
            errorMessage = "Models not loaded."
            return
        }
        guard let pixelBuffer = ImagePreprocessor.preprocessForModel(image) else {
            errorMessage = "Could not prepare image for the model."
            return
        }
        do {
            let cupOut = try cup.prediction(input: pixelBuffer)
            let discOut = try disc.prediction(input: pixelBuffer)
            let cupMask = try CDRCalculator.multiArrayToBoolMask(cupOut.var_, threshold: maskThreshold)
            let discMask = try CDRCalculator.multiArrayToBoolMask(discOut.var_, threshold: maskThreshold)
            cdrValue = CDRCalculator.vcdrFromMasks(cupMask: cupMask, discMask: discMask)
            resultImage = image
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}
