//
//  CDRCalculator.swift
//  GlaucomAI
//
//  Same logic as cdr_infer.py / cdr_eval.py: vertical_diameter then vcdr_from_masks.
//

import CoreML

enum CDRCalculator {

    /// Vertical cup-to-disc ratio. Mirrors Python vcdr_from_masks():
    /// cup = cup & disc, disc_h = vertical_diameter(disc), cup_h = vertical_diameter(cup), return cup_h / disc_h
    static func vcdrFromMasks(cupMask: MLMultiArray, discMask: MLMultiArray) -> Double? {
        let h = 256
        let w = 256
        var cupRowsHavePixel = [Bool](repeating: false, count: h)
        var discRowsHavePixel = [Bool](repeating: false, count: h)

        for y in 0..<h {
            for x in 0..<w {
                let cv = valueAt(y: y, x: x, in: cupMask)
                let dv = valueAt(y: y, x: x, in: discMask)
                let inCup = cv > 0.5
                let inDisc = dv > 0.5
                if inCup { cupRowsHavePixel[y] = true }
                if inDisc { discRowsHavePixel[y] = true }
            }
        }

        // cup = cup & disc (enforce containment), then vertical diameter of cup only within disc
        var clippedCupRowsHavePixel = [Bool](repeating: false, count: h)
        for y in 0..<h {
            if !discRowsHavePixel[y] { continue }
            for x in 0..<w {
                let cv = valueAt(y: y, x: x, in: cupMask)
                let dv = valueAt(y: y, x: x, in: discMask)
                if cv > 0.5 && dv > 0.5 {
                    clippedCupRowsHavePixel[y] = true
                    break
                }
            }
        }

        guard let discH = verticalDiameter(rowsHavePixel: discRowsHavePixel), discH > 0 else { return nil }
        guard let cupH = verticalDiameter(rowsHavePixel: clippedCupRowsHavePixel) else { return 0 }
        return min(1, max(0, Double(cupH) / Double(discH)))
    }

    /// Vertical diameter: last row index - first row index + 1 where row has any pixel.
    /// Mirrors Python vertical_diameter(mask): rows = mask.any(axis=1), idx = where(rows), return idx[-1]-idx[0]+1
    private static func verticalDiameter(rowsHavePixel: [Bool]) -> Int? {
        guard let first = rowsHavePixel.firstIndex(where: { $0 }),
              let last = rowsHavePixel.lastIndex(where: { $0 }) else { return nil }
        return last - first + 1
    }

    /// Linear index into last two dimensions (works for [1,1,H,W] or [1,H,W]).
    private static func valueAt(y: Int, x: Int, in array: MLMultiArray) -> Float {
        let shape = array.shape.map { $0.intValue }
        let height = shape.count >= 2 ? shape[shape.count - 2] : 256
        let width  = shape.count >= 1 ? shape[shape.count - 1] : 256
        guard y >= 0, y < height, x >= 0, x < width else { return 0 }
        let strides = array.strides.map { $0.intValue }
        let sy = shape.count >= 2 ? strides[shape.count - 2] : width
        let sx = shape.count >= 1 ? strides[shape.count - 1] : 1
        let offset = y * sy + x * sx
        return array[offset].floatValue
    }
}
