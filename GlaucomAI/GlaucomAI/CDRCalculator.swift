//
//  CDRCalculator.swift
//  GlaucomAI
//
//  Vertical Cup-to-Disc Ratio (vCDR) calculation matching cdr_infer.py and cdr_eval.py:
//  vertical_diameter(mask) and vcdr_from_masks(cup, disc).
//

import Foundation
import CoreML

enum CDRCalculator {

    /// Converts Core ML model output (MLMultiArray) to a 2D Bool mask.
    /// Supports shapes [1,1,H,W], [1,H,W], or [H,W].
    static func multiArrayToBoolMask(_ arr: MLMultiArray, threshold: Float = 0.5) throws -> [[Bool]] {
        let shape = arr.shape.map { $0.intValue }
        let h: Int
        let w: Int
        if shape.count == 4 {
            h = shape[2]; w = shape[3]
        } else if shape.count == 3 {
            h = shape[1]; w = shape[2]
        } else if shape.count == 2 {
            h = shape[0]; w = shape[1]
        } else {
            throw NSError(domain: "CDRCalculator", code: 1, userInfo: [NSLocalizedDescriptionKey: "Unexpected MLMultiArray shape: \(shape)"])
        }
        var mask = [[Bool]](repeating: [Bool](repeating: false, count: w), count: h)
        let ptr = UnsafeMutablePointer<Float32>(OpaquePointer(arr.dataPointer))
        func index(_ y: Int, _ x: Int) -> Int {
            if shape.count == 4 { return ((0 * shape[1] + 0) * h + y) * w + x }
            if shape.count == 3 { return (0 * h + y) * w + x }
            return y * w + x
        }
        for y in 0..<h {
            for x in 0..<w {
                mask[y][x] = ptr[index(y, x)] > threshold
            }
        }
        return mask
    }

    /// Vertical diameter of a binary mask: height in rows that contain at least one true pixel.
    /// Matches cdr_infer.vertical_diameter / cdr_eval.vertical_diameter.
    static func verticalDiameter(mask: [[Bool]]) -> Int? {
        let h = mask.count
        guard h > 0 else { return nil }
        var first: Int?
        var last: Int?
        for y in 0..<h {
            if mask[y].contains(true) {
                if first == nil { first = y }
                last = y
            }
        }
        guard let f = first, let l = last else { return nil }
        return l - f + 1
    }

    /// vCDR = cup_vertical_diameter / disc_vertical_diameter, with cup constrained to disc.
    /// Matches cdr_infer.vcdr_from_masks / cdr_eval.vcdr_from_masks.
    static func vcdrFromMasks(cupMask: [[Bool]], discMask: [[Bool]]) -> Double? {
        let h = cupMask.count
        guard h > 0 else { return nil }
        let w = cupMask[0].count

        // Enforce cup inside disc (cup &= disc), matching Python
        var clippedCup = [[Bool]](repeating: [Bool](repeating: false, count: w), count: h)
        for y in 0..<h {
            for x in 0..<w {
                clippedCup[y][x] = cupMask[y][x] && discMask[y][x]
            }
        }

        guard let cupH = verticalDiameter(mask: clippedCup),
              let discH = verticalDiameter(mask: discMask),
              discH > 0 else { return nil }

        return Double(cupH) / Double(discH)
    }
}
