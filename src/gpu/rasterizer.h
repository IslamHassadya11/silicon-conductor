// Triangle setup and rasterization, in the style of fixed-function GPU hardware.
//
// Screen positions are snapped to 8-bit sub-pixel fixed point, and coverage is
// decided with integer edge functions. With the top-left fill rule, a pixel
// center that falls exactly on an edge shared by two triangles is drawn by
// exactly one of them: no gaps and no double-blended pixels.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "../common/math.h"
#include "../common/packets.h"

namespace tgd {

constexpr int kSubpixelBits = 8;
constexpr std::int64_t kSubpixelOne = 1 << kSubpixelBits;

// A vertex after the viewport transform. Attributes are stored divided by w,
// so they can be interpolated linearly in screen space and then corrected
// for perspective.
struct ScreenVertex {
    float x = 0, y = 0;  // pixels, y pointing down
    float z = 0;         // depth in [0, 1]
    float invW = 1;
    Vec3 colorOverW;
    Vec3 normalOverW;
};

struct Primitive {
    ScreenVertex v[3];
    std::int64_t fx[3] = {}, fy[3] = {};  // fixed-point positions
    std::int64_t area = 0;                // twice the signed area, fixed point squared
    int minX = 0, minY = 0, maxX = -1, maxY = -1;  // pixel bounding box, inclusive
    // State captured at draw time, since a tile pass mixes primitives from many draws.
    bool depthTest = true, depthWrite = true;
    Shading shading = Shading::Lambert;
    Vec3 lightDir;
    float ambient = 0.2f;
};

// Edge function of a->b at p: positive when p is on the inner side of a
// clockwise (on screen) triangle.
inline std::int64_t edge(std::int64_t ax, std::int64_t ay, std::int64_t bx, std::int64_t by,
                         std::int64_t px, std::int64_t py) {
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

// Top-left rule for y-down screens and clockwise triangles: a "top" edge is
// horizontal and goes right; a "left" edge goes up.
inline bool isTopLeft(std::int64_t ax, std::int64_t ay, std::int64_t bx, std::int64_t by) {
    std::int64_t dx = bx - ax, dy = by - ay;
    return (dy == 0 && dx > 0) || dy < 0;
}

// Snaps to fixed point, applies culling and computes the clamped bounding box.
// Returns false when the primitive produces no pixels.
inline bool setupPrimitive(Primitive& p, CullMode cull, int width, int height) {
    for (int i = 0; i < 3; ++i) {
        p.fx[i] = static_cast<std::int64_t>(std::lround(p.v[i].x * kSubpixelOne));
        p.fy[i] = static_cast<std::int64_t>(std::lround(p.v[i].y * kSubpixelOne));
    }
    p.area = edge(p.fx[0], p.fy[0], p.fx[1], p.fy[1], p.fx[2], p.fy[2]);
    if (p.area == 0) return false;
    // Clockwise on screen (positive area) is front-facing, as in Direct3D.
    bool front = p.area > 0;
    if ((cull == CullMode::Back && !front) || (cull == CullMode::Front && front)) return false;
    if (!front) {  // make every primitive clockwise so one inside test works
        std::swap(p.v[1], p.v[2]);
        std::swap(p.fx[1], p.fx[2]);
        std::swap(p.fy[1], p.fy[2]);
        p.area = -p.area;
    }
    auto lo = [](std::int64_t v) { return static_cast<int>(v >> kSubpixelBits); };
    auto hi = [](std::int64_t v) { return static_cast<int>((v + kSubpixelOne - 1) >> kSubpixelBits); };
    p.minX = std::max(0, lo(std::min({p.fx[0], p.fx[1], p.fx[2]})));
    p.minY = std::max(0, lo(std::min({p.fy[0], p.fy[1], p.fy[2]})));
    p.maxX = std::min(width - 1, hi(std::max({p.fx[0], p.fx[1], p.fx[2]})));
    p.maxY = std::min(height - 1, hi(std::max({p.fy[0], p.fy[1], p.fy[2]})));
    return p.minX <= p.maxX && p.minY <= p.maxY;
}

// Calls frag(x, y, b0, b1, b2) for every covered pixel of the primitive inside
// the rectangle [x0, x1] x [y0, y1], with screen-space barycentric weights.
template <typename Frag>
void rasterize(const Primitive& p, int x0, int y0, int x1, int y1, Frag&& frag) {
    x0 = std::max(x0, p.minX);
    y0 = std::max(y0, p.minY);
    x1 = std::min(x1, p.maxX);
    y1 = std::min(y1, p.maxY);
    // Edges that are not top-left must be strictly positive to own a pixel.
    const std::int64_t bias0 = isTopLeft(p.fx[1], p.fy[1], p.fx[2], p.fy[2]) ? 0 : 1;
    const std::int64_t bias1 = isTopLeft(p.fx[2], p.fy[2], p.fx[0], p.fy[0]) ? 0 : 1;
    const std::int64_t bias2 = isTopLeft(p.fx[0], p.fy[0], p.fx[1], p.fy[1]) ? 0 : 1;
    const float invArea = 1.0f / static_cast<float>(p.area);
    for (int y = y0; y <= y1; ++y) {
        std::int64_t py = (static_cast<std::int64_t>(y) << kSubpixelBits) + kSubpixelOne / 2;
        for (int x = x0; x <= x1; ++x) {
            std::int64_t px = (static_cast<std::int64_t>(x) << kSubpixelBits) + kSubpixelOne / 2;
            std::int64_t w0 = edge(p.fx[1], p.fy[1], p.fx[2], p.fy[2], px, py);
            std::int64_t w1 = edge(p.fx[2], p.fy[2], p.fx[0], p.fy[0], px, py);
            std::int64_t w2 = edge(p.fx[0], p.fy[0], p.fx[1], p.fy[1], px, py);
            if (w0 < bias0 || w1 < bias1 || w2 < bias2) continue;
            frag(x, y, w0 * invArea, w1 * invArea, w2 * invArea);
        }
    }
}

}  // namespace tgd
