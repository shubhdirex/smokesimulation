#pragma once

#include "MACGrid.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace FluidSolver {

// Returns true for obstacle cells AND out-of-bounds outer box walls.
inline bool isSolid(const MACGrid& grid,
                    const std::vector<std::uint8_t>& solid,
                    int i, int j) {
    if (i < 0 || i >= grid.width || j < 0 || j >= grid.height) {
        return true;
    }
    return solid[grid.idxCell(i, j)] != 0;
}

// Seals the outer box walls AND any interior face touching a solid cell.
inline void enforceSolidWalls(MACGrid& grid,
                              const std::vector<std::uint8_t>& solid) {
    for (int j = 0; j < grid.height; ++j) {
        for (int i = 0; i <= grid.width; ++i) {
            if (isSolid(grid, solid, i, j) || isSolid(grid, solid, i - 1, j)) {
                grid.u[grid.idxU(i, j)] = 0.0f;
            }
        }
    }

    for (int j = 0; j <= grid.height; ++j) {
        for (int i = 0; i < grid.width; ++i) {
            if (isSolid(grid, solid, i, j) || isSolid(grid, solid, i, j - 1)) {
                grid.v[grid.idxV(i, j)] = 0.0f;
            }
        }
    }
}

// Net outflow per fluid cell; solid cells are forced to 0.
inline void computeDivergence(MACGrid& grid,
                              const std::vector<std::uint8_t>& solid) {
    const float invDx = 1.0f / grid.dx;

    for (int j = 0; j < grid.height; ++j) {
        for (int i = 0; i < grid.width; ++i) {
            if (isSolid(grid, solid, i, j)) {
                grid.divergence[grid.idxCell(i, j)] = 0.0f;
                continue;
            }

            float right  = grid.u[grid.idxU(i + 1, j)];
            float left   = grid.u[grid.idxU(i, j)];
            float bottom = grid.v[grid.idxV(i, j)];
            float top    = grid.v[grid.idxV(i, j + 1)];

            grid.divergence[grid.idxCell(i, j)] =
                ((right - left) + (top - bottom)) * invDx;
        }
    }
}

inline float maxAbsDivergence(const MACGrid& grid) {
    float maxVal = 0.0f;
    for (float d : grid.divergence) {
        maxVal = std::max(maxVal, std::abs(d));
    }
    return maxVal;
}

// Solves laplacian(p) = (rho / dt) * div(u) over fluid cells only.
inline void solvePressure(MACGrid& grid,
                          const std::vector<std::uint8_t>& solid,
                          float dt, float rho,
                          int iterations = 60, float omega = 1.7f) {
    std::fill(grid.pressure.begin(), grid.pressure.end(), 0.0f);

    const float scale = (rho * grid.dx * grid.dx) / dt;

    for (int iter = 0; iter < iterations; ++iter) {
        for (int j = 0; j < grid.height; ++j) {
            for (int i = 0; i < grid.width; ++i) {
                if (isSolid(grid, solid, i, j)) {
                    grid.pressure[grid.idxCell(i, j)] = 0.0f;
                    continue;
                }

                float sumP = 0.0f;
                int count = 0;

                if (!isSolid(grid, solid, i - 1, j)) {
                    sumP += grid.pressure[grid.idxCell(i - 1, j)];
                    ++count;
                }
                if (!isSolid(grid, solid, i + 1, j)) {
                    sumP += grid.pressure[grid.idxCell(i + 1, j)];
                    ++count;
                }
                if (!isSolid(grid, solid, i, j - 1)) {
                    sumP += grid.pressure[grid.idxCell(i, j - 1)];
                    ++count;
                }
                if (!isSolid(grid, solid, i, j + 1)) {
                    sumP += grid.pressure[grid.idxCell(i, j + 1)];
                    ++count;
                }

                if (count == 0) {
                    continue;
                }

                float rhs     = grid.divergence[grid.idxCell(i, j)] * scale;
                float targetP = (sumP - rhs) / static_cast<float>(count);
                float oldP    = grid.pressure[grid.idxCell(i, j)];
                grid.pressure[grid.idxCell(i, j)] = oldP + omega * (targetP - oldP);
            }
        }
    }
}

// Subtracts (dt / rho) * grad(p) across faces separating two fluid cells.
inline void subtractPressureGradient(MACGrid& grid,
                                     const std::vector<std::uint8_t>& solid,
                                     float dt, float rho) {
    const float scale = dt / (rho * grid.dx);

    for (int j = 0; j < grid.height; ++j) {
        for (int i = 1; i < grid.width; ++i) {
            if (isSolid(grid, solid, i - 1, j) || isSolid(grid, solid, i, j)) {
                continue;
            }

            float pRight = grid.pressure[grid.idxCell(i, j)];
            float pLeft  = grid.pressure[grid.idxCell(i - 1, j)];
            grid.u[grid.idxU(i, j)] -= scale * (pRight - pLeft);
        }
    }

    for (int j = 1; j < grid.height; ++j) {
        for (int i = 0; i < grid.width; ++i) {
            if (isSolid(grid, solid, i, j - 1) || isSolid(grid, solid, i, j)) {
                continue;
            }

            float pTop    = grid.pressure[grid.idxCell(i, j)];
            float pBottom = grid.pressure[grid.idxCell(i, j - 1)];
            grid.v[grid.idxV(i, j)] -= scale * (pTop - pBottom);
        }
    }
}

// =========================================================================
// Milestone 4: Semi-Lagrangian Advection
// =========================================================================

inline float sampleField(const std::vector<float>& field,
                         int fieldW, int fieldH,
                         float fx, float fy) {
    const int maxI = fieldW - 1;
    const int maxJ = fieldH - 1;

    fx = std::clamp(fx, 0.0f, static_cast<float>(maxI));
    fy = std::clamp(fy, 0.0f, static_cast<float>(maxJ));

    int i0 = static_cast<int>(std::floor(fx));
    int j0 = static_cast<int>(std::floor(fy));
    int i1 = std::min(i0 + 1, maxI);
    int j1 = std::min(j0 + 1, maxJ);

    float tx = fx - static_cast<float>(i0);
    float ty = fy - static_cast<float>(j0);

    float v00 = field[i0 + j0 * fieldW];
    float v10 = field[i1 + j0 * fieldW];
    float v01 = field[i0 + j1 * fieldW];
    float v11 = field[i1 + j1 * fieldW];

    float bottom = v00 + tx * (v10 - v00);
    float top    = v01 + tx * (v11 - v01);
    return bottom + ty * (top - bottom);
}

inline float sampleU(const MACGrid& grid, const std::vector<float>& uField,
                     float wx, float wy) {
    return sampleField(uField, grid.width + 1, grid.height,
                       wx / grid.dx, wy / grid.dx - 0.5f);
}

inline float sampleV(const MACGrid& grid, const std::vector<float>& vField,
                     float wx, float wy) {
    return sampleField(vField, grid.width, grid.height + 1,
                       wx / grid.dx - 0.5f, wy / grid.dx);
}

inline float sampleCell(const MACGrid& grid, const std::vector<float>& cellField,
                        float wx, float wy) {
    return sampleField(cellField, grid.width, grid.height,
                       wx / grid.dx - 0.5f, wy / grid.dx - 0.5f);
}

inline void advectScalar(const MACGrid& grid,
                         const std::vector<std::uint8_t>& solid,
                         const std::vector<float>& src,
                         std::vector<float>& dst,
                         float dt, float dissipation = 1.0f) {
    std::fill(dst.begin(), dst.end(), 0.0f);

    for (int j = 0; j < grid.height; ++j) {
        for (int i = 0; i < grid.width; ++i) {
            if (isSolid(grid, solid, i, j)) {
                continue;
            }

            float wx = (i + 0.5f) * grid.dx;
            float wy = (j + 0.5f) * grid.dx;

            float vx = sampleU(grid, grid.u, wx, wy);
            float vy = sampleV(grid, grid.v, wx, wy);
            float prevX = wx - dt * vx;
            float prevY = wy - dt * vy;

            dst[grid.idxCell(i, j)] =
                sampleCell(grid, src, prevX, prevY) * dissipation;
        }
    }
}

inline void advectVelocity(MACGrid& grid,
                           const std::vector<std::uint8_t>& solid,
                           std::vector<float>& uTemp,
                           std::vector<float>& vTemp,
                           float dt, float dissipation = 1.0f) {
    std::fill(uTemp.begin(), uTemp.end(), 0.0f);
    std::fill(vTemp.begin(), vTemp.end(), 0.0f);

    for (int j = 0; j < grid.height; ++j) {
        for (int i = 1; i < grid.width; ++i) {
            if (isSolid(grid, solid, i - 1, j) || isSolid(grid, solid, i, j)) {
                continue;
            }

            float wx = i * grid.dx;
            float wy = (j + 0.5f) * grid.dx;

            float vx = grid.u[grid.idxU(i, j)];
            float vy = sampleV(grid, grid.v, wx, wy);
            float prevX = wx - dt * vx;
            float prevY = wy - dt * vy;

            uTemp[grid.idxU(i, j)] =
                sampleU(grid, grid.u, prevX, prevY) * dissipation;
        }
    }

    for (int j = 1; j < grid.height; ++j) {
        for (int i = 0; i < grid.width; ++i) {
            if (isSolid(grid, solid, i, j - 1) || isSolid(grid, solid, i, j)) {
                continue;
            }

            float wx = (i + 0.5f) * grid.dx;
            float wy = j * grid.dx;

            float vx = sampleU(grid, grid.u, wx, wy);
            float vy = grid.v[grid.idxV(i, j)];
            float prevX = wx - dt * vx;
            float prevY = wy - dt * vy;

            vTemp[grid.idxV(i, j)] =
                sampleV(grid, grid.v, prevX, prevY) * dissipation;
        }
    }

    std::swap(grid.u, uTemp);
    std::swap(grid.v, vTemp);
}

// =========================================================================
// Milestone 5: Vorticity Confinement (brings back crisp swirls)
// =========================================================================

// Computes 2D scalar curl w = dv/dx - du/dy at interior fluid cell centers.
inline void computeVorticity(const MACGrid& grid,
                             const std::vector<std::uint8_t>& solid,
                             std::vector<float>& curl) {
    std::fill(curl.begin(), curl.end(), 0.0f);
    const float inv2Dx = 0.5f / grid.dx;

    for (int j = 1; j < grid.height - 1; ++j) {
        for (int i = 1; i < grid.width - 1; ++i) {
            if (isSolid(grid, solid, i, j)) {
                continue;
            }

            // Cell-centered velocities of the 4 neighbor cells:
            float vR = 0.5f * (grid.v[grid.idxV(i + 1, j)] + grid.v[grid.idxV(i + 1, j + 1)]);
            float vL = 0.5f * (grid.v[grid.idxV(i - 1, j)] + grid.v[grid.idxV(i - 1, j + 1)]);
            float uT = 0.5f * (grid.u[grid.idxU(i, j + 1)] + grid.u[grid.idxU(i + 1, j + 1)]);
            float uB = 0.5f * (grid.u[grid.idxU(i, j - 1)] + grid.u[grid.idxU(i + 1, j - 1)]);

            // TODO 1: Write the central-difference 2D curl into curl[grid.idxCell(i, j)]:
              curl[grid.idxCell(i, j)] = ((vR - vL) - (uT - uB)) * inv2Dx;
            
        }
    }
}

// Adds confinement force f = epsilon * dx * (N x w) onto adjacent fluid faces.
inline void applyVorticityConfinement(MACGrid& grid,
                                       const std::vector<std::uint8_t>& solid,
                                       const std::vector<float>& curl,
                                       float dt, float epsilon) {
    if (epsilon <= 0.0f) {
        return;
    }

    const float inv2Dx = 0.5f / grid.dx;

    for (int j = 1; j < grid.height - 1; ++j) {
        for (int i = 1; i < grid.width - 1; ++i) {
            // Skip cells bordering solids so wall stair-steps don't inject noisy curl.
            if (isSolid(grid, solid, i, j) ||
                isSolid(grid, solid, i - 1, j) ||
                isSolid(grid, solid, i + 1, j) ||
                isSolid(grid, solid, i, j - 1) ||
                isSolid(grid, solid, i, j + 1)) {
                continue;
            }

            // TODO 2:
            //   1. Gradient of |curl|:
                   float dwDx = (std::abs(curl[grid.idxCell(i + 1, j)]) -
                                 std::abs(curl[grid.idxCell(i - 1, j)])) * inv2Dx;
                   float dwDy = (std::abs(curl[grid.idxCell(i, j + 1)]) -
                                 std::abs(curl[grid.idxCell(i, j - 1)])) * inv2Dx;
            //   2. Normalize safely:
                   float len = std::sqrt(dwDx * dwDx + dwDy * dwDy) + 1e-5f;
                   float nx = dwDx / len;
                   float ny = dwDy / len;
            //   3. Cross product (N x w) * (epsilon * dx):
                   float w  = curl[grid.idxCell(i, j)];
                   float fx = epsilon * grid.dx * (ny * w);
                   float fy = epsilon * grid.dx * (-nx * w);
            //   4. Split half the force onto each side face (avoids double-counting
            //      when two neighboring fluid cells share a face):
                   float halfDtFx = 0.5f * dt * fx;
                   float halfDtFy = 0.5f * dt * fy;
                   grid.u[grid.idxU(i, j)]     += halfDtFx;
                   grid.u[grid.idxU(i + 1, j)] += halfDtFx;
                   grid.v[grid.idxV(i, j)]     += halfDtFy;
                   grid.v[grid.idxV(i, j + 1)] += halfDtFy;


            
        }
    }
}

}  // namespace FluidSolver