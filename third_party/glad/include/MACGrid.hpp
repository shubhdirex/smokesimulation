#pragma once

#include <cassert>
#include <vector>

struct MACGrid {
    int width;
    int height;
    float dx;

    std::vector<float> pressure;    // size: width * height
    std::vector<float> divergence;  // size: width * height
    std::vector<float> u;           // size: (width + 1) * height
    std::vector<float> v;           // size: width * (height + 1)

    MACGrid(int w, int h)
        : width(w),
          height(h),
          dx(1.0f / static_cast<float>(h)),
          pressure(w * h, 0.0f),
          divergence(w * h, 0.0f),
          u((w + 1) * h, 0.0f),
          v(w * (h + 1), 0.0f) {
        assert(w > 0 && h > 0);
    }

    // Cell-centered index (pressure, divergence)
    inline int idxCell(int i, int j) const {
        assert(i >= 0 && i < width && j >= 0 && j < height);
        return i + j * width;
    }

    // Vertical face index (horizontal velocity u)
    inline int idxU(int i, int j) const {
        assert(i >= 0 && i <= width && j >= 0 && j < height);
        return i + j * (width + 1);
    }

    // Horizontal face index (vertical velocity v)
    inline int idxV(int i, int j) const {
        assert(i >= 0 && i < width && j >= 0 && j <= height);
        return i + j * width;
    }
};