// Stream of little-endian frames: u32 rows, cols, method, then row-major float32 XYZ.
// Results in order: u32 filled count, followed by the grid with the same dimensions.
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <opencv2/core.hpp>
#include "vc/core/util/InpaintSurface.hpp"

int main() try {
    static_assert(sizeof(cv::Vec3f) == 12);
    cv::setNumThreads(1);
    while (std::cin.peek() != EOF) {
        std::uint32_t shape[3];
        if (!std::cin.read(reinterpret_cast<char*>(shape), sizeof(shape))) {
            throw std::runtime_error("Truncated frame");
        }
        const auto h = shape[0], w = shape[1], method = shape[2];
        if (h == 0 || w == 0 || h > 1024 || w > 1024 || method > 2) {
            throw std::runtime_error("Unsupported dimensions or method");
        }
        cv::Mat_<cv::Vec3f> grid(h, w);
        const auto size = h * w * sizeof(cv::Vec3f);
        if (!std::cin.read(reinterpret_cast<char*>(grid.data), size)) {
            throw std::runtime_error("Truncated XYZ data");
        }
        using namespace vc::core::util;
        std::uint32_t count = (method == 0 ? inpaintSurfaceHoles(grid)
            : inpaintSurfaceHolesKoiter(grid, method == 1 ? 50 : 0));
        std::cout.write(reinterpret_cast<const char*>(&count), sizeof(count));
        std::cout.write(reinterpret_cast<const char*>(grid.data), size);
        if (!std::cout) throw std::runtime_error("Output failed");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
