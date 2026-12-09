// Procedural meshes for the demo scene. Triangles are wound so that they are
// clockwise when seen from outside, which is front-facing in Direct3D.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include "../src/umd/umd.h"

namespace demo {

using tgd::Vec3;
using tgd::Vertex;

struct Mesh {
    std::vector<Vertex> vertices;
    std::vector<std::uint32_t> indices;

    // Adds a triangle, flipping it if needed so that its face points along `outward`.
    void tri(std::uint32_t a, std::uint32_t b, std::uint32_t c, Vec3 outward) {
        Vec3 n = tgd::cross(vertices[b].position - vertices[a].position,
                            vertices[c].position - vertices[a].position);
        if (tgd::dot(n, outward) < 0) std::swap(b, c);
        indices.insert(indices.end(), {a, b, c});
    }
};

inline Mesh cube(Vec3 color) {
    Mesh m;
    const Vec3 normals[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (Vec3 n : normals) {
        Vec3 u = std::fabs(n.y) > 0.5f ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
        Vec3 v = tgd::cross(n, u);
        auto base = static_cast<std::uint32_t>(m.vertices.size());
        for (int i = 0; i < 4; ++i) {
            float su = (i == 1 || i == 2) ? 1.f : -1.f;
            float sv = (i >= 2) ? 1.f : -1.f;
            Vec3 p = n * 0.5f + u * (0.5f * su) + v * (0.5f * sv);
            m.vertices.push_back({p, n, color});
        }
        m.tri(base, base + 1, base + 2, n);
        m.tri(base, base + 2, base + 3, n);
    }
    return m;
}

inline Mesh sphere(Vec3 color, int slices = 32, int stacks = 20) {
    Mesh m;
    const float pi = 3.14159265f;
    for (int i = 0; i <= stacks; ++i) {
        float phi = pi * i / stacks;
        for (int j = 0; j <= slices; ++j) {
            float theta = 2 * pi * j / slices;
            Vec3 n{std::sin(phi) * std::cos(theta), std::cos(phi), std::sin(phi) * std::sin(theta)};
            m.vertices.push_back({n * 0.5f, n, color});
        }
    }
    for (int i = 0; i < stacks; ++i)
        for (int j = 0; j < slices; ++j) {
            auto a = static_cast<std::uint32_t>(i * (slices + 1) + j);
            auto b = a + 1, c = a + static_cast<std::uint32_t>(slices + 1), d = c + 1;
            Vec3 out = m.vertices[a].normal + m.vertices[d].normal;
            if (i != 0) m.tri(a, c, b, out);
            if (i != stacks - 1) m.tri(b, c, d, out);
        }
    return m;
}

// A flat checkerboard on y = 0, facing up.
inline Mesh floorGrid(int cells, float size) {
    Mesh m;
    float step = size / cells, half = size / 2;
    for (int z = 0; z < cells; ++z)
        for (int x = 0; x < cells; ++x) {
            Vec3 c = ((x + z) % 2) ? Vec3{0.85f, 0.85f, 0.88f} : Vec3{0.25f, 0.32f, 0.45f};
            float x0 = -half + x * step, z0 = -half + z * step;
            auto base = static_cast<std::uint32_t>(m.vertices.size());
            m.vertices.push_back({{x0, 0, z0}, {0, 1, 0}, c});
            m.vertices.push_back({{x0 + step, 0, z0}, {0, 1, 0}, c});
            m.vertices.push_back({{x0 + step, 0, z0 + step}, {0, 1, 0}, c});
            m.vertices.push_back({{x0, 0, z0 + step}, {0, 1, 0}, c});
            m.tri(base, base + 1, base + 2, {0, 1, 0});
            m.tri(base, base + 2, base + 3, {0, 1, 0});
        }
    return m;
}

}  // namespace demo
