//
//  ImageExtensions.swift
//  GlaucomAI
//
//  Preprocessing matches Python (cdr_infer.py / train.py):
//  LongestMaxSize(256) + PadIfNeeded(256, 256, fill=0) + Normalize(mean=0, std=1, max_pixel_value=255).
//  Core ML model is exported with scale=1/255 so 0–255 buffer becomes [0,1].
//

import UIKit
import CoreVideo

extension UIImage {

    /// Resize so longest side = maxSide, then pad to maxSide×maxSide with black. Matches Python LongestMaxSize + PadIfNeeded.
    func letterboxed(maxSide: Int = 256) -> UIImage? {
        let w = size.width
        let h = size.height
        guard w > 0, h > 0 else { return nil }
        let scale = min(CGFloat(maxSide) / w, CGFloat(maxSide) / h)
        let scaledW = (w * scale).rounded()
        let scaledH = (h * scale).rounded()
        let padW = CGFloat(maxSide) - scaledW
        let padH = CGFloat(maxSide) - scaledH
        let insetX = padW / 2
        let insetY = padH / 2

        let renderer = UIGraphicsImageRenderer(size: CGSize(width: maxSide, height: maxSide))
        let image = renderer.image { ctx in
            UIColor.black.setFill()
            ctx.fill(CGRect(x: 0, y: 0, width: maxSide, height: maxSide))
            draw(in: CGRect(x: insetX, y: insetY, width: scaledW, height: scaledH))
        }
        return image
    }

    /// Resize to the given size (stretch). Use letterboxed(maxSide:) for model input to match Python.
    func resized(to size: CGSize) -> UIImage? {
        UIGraphicsBeginImageContextWithOptions(size, false, 1)
        defer { UIGraphicsEndImageContext() }
        draw(in: CGRect(origin: .zero, size: size))
        return UIGraphicsGetImageFromCurrentImageContext()
    }

    /// Convert to CVPixelBuffer for Core ML (RGB, 8-bit per component).
    func pixelBufferForCoreML() -> CVPixelBuffer? {
        let w = Int(size.width)
        let h = Int(size.height)
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
        ]
        var buffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            w, h,
            kCVPixelFormatType_32ARGB,
            attrs as CFDictionary,
            &buffer
        )
        guard status == kCVReturnSuccess, let pb = buffer else { return nil }

        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }

        guard let ctx = CGContext(
            data: CVPixelBufferGetBaseAddress(pb),
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(pb),
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue
        ), let cgImage = cgImage else { return nil }

        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
        return pb
    }
}
