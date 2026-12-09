// Decode into sRGB, then compute the population SD of linear relative luminance.
import Foundation
import CoreGraphics
import ImageIO

let linear = (0...255).map { byte -> Double in
    let v = Double(byte) / 255
    return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4)
}
let srgb = CGColorSpace(name: CGColorSpace.sRGB)!
for path in CommandLine.arguments.dropFirst() {
    try autoreleasepool {
        guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw NSError(domain: path, code: 1)
        }
        let count = image.width * image.height
        var bytes = [UInt8](repeating: 0, count: count * 4)
        try bytes.withUnsafeMutableBytes { buffer in
            let format = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.noneSkipLast.rawValue
            guard let ctx = CGContext(data: buffer.baseAddress, width: image.width, height: image.height,
                                      bitsPerComponent: 8, bytesPerRow: image.width * 4,
                                      space: srgb, bitmapInfo: format) else { throw NSError(domain: path, code: 2) }
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        }
        var mean = 0.0
        var m2 = 0.0
        for i in 0..<count {
            let k = 4 * i
            let y = 0.2126 * linear[Int(bytes[k])] + 0.7152 * linear[Int(bytes[k+1])] + 0.0722 * linear[Int(bytes[k+2])]
            let delta = y - mean
            mean += delta / Double(i + 1)
            m2 += delta * (y - mean)
        }
        print(sqrt(m2 / Double(count)))
    }
}
