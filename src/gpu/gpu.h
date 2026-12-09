// A simulated tile-based GPU.
//
// A front-end thread plays the command processor: it takes jobs from the
// kernel driver's ring, decodes packets from GPU memory through the MMU, runs
// vertex processing, and bins every visible triangle into 16x16-pixel tiles.
// When a render pass ends, "shader cores" (worker threads) each take tiles and
// render them in on-chip tile memory, writing each finished tile to the render
// target once. This is how tile-based mobile GPUs save memory bandwidth, and a
// clear at the start of a pass costs no memory writes at all.
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../kmd/kmd.h"
#include "mmu.h"
#include "rasterizer.h"

namespace tgd {

constexpr int kTileSize = 16;

struct GpuStats {
    std::uint64_t jobs = 0;
    std::uint64_t packets = 0;
    std::uint64_t draws = 0;
    std::uint64_t verticesShaded = 0;
    std::uint64_t vertexCacheHits = 0;
    std::uint64_t trianglesIn = 0;
    std::uint64_t trianglesCulled = 0;
    std::uint64_t trianglesNearClipped = 0;
    std::uint64_t tileBinEntries = 0;
    std::uint64_t renderPasses = 0;
    std::uint64_t tilesRendered = 0;
    std::uint64_t fragmentsShaded = 0;
    std::uint64_t fragmentsDepthRejected = 0;
    std::uint64_t bytesWritten = 0;
    std::uint64_t bytesLoaded = 0;
    std::uint64_t clearsAsLoadOp = 0;
    std::uint64_t tlbHits = 0;
    std::uint64_t tlbMisses = 0;
};

class Gpu {
public:
    Gpu(Kmd& kmd, unsigned shaderCores = 4);
    ~Gpu();
    void start();
    void stop();

    GpuStats stats();
    // (context, fence) of every job in execution order. Used by tests.
    std::vector<std::pair<std::uint32_t, std::uint64_t>> executionLog();
    void setTrace(bool on) { trace_ = on; }

private:
    struct VsOut {
        Vec4 clip;
        Vec3 color;
        Vec3 normal;
    };
    struct Target {
        GpuVA va = 0;
        std::uint32_t width = 0, height = 0;
        bool operator==(const Target& o) const {
            return va == o.va && width == o.width && height == o.height;
        }
    };
    struct State {
        std::uint32_t pipeline[4] = {};
        bool havePipeline = false;
        GpuVA vbVA = 0;
        std::uint32_t vbSize = 0, vbStride = 0;
        bool haveVB = false;
        GpuVA ibVA = 0;
        std::uint32_t ibCount = 0;
        bool haveIB = false;
        Mat4 mvp, model;
        Vec3 lightDir{0, -1, 0};
        float ambient = 0.2f;
    };
    struct Pass {
        std::optional<Target> color, depth;
        std::optional<std::uint32_t> clearColor;
        std::optional<float> clearDepth;
        std::vector<Primitive> prims;
        std::vector<std::vector<std::uint32_t>> bins;
        int tilesX = 0, tilesY = 0;
    };

    void run();
    JobResult execute(const Job& job);
    bool draw(Mmu& mmu, std::uint32_t count, std::uint32_t first, std::int32_t baseVertex,
              std::string& fault);
    bool fetchVertex(Mmu& mmu, std::uint32_t index, VsOut& out);
    void emitTriangle(const VsOut& a, const VsOut& b, const VsOut& c);
    void binPrimitive(Primitive& p);
    bool endPass(std::string& fault);
    void beginPassIfNeeded();
    void renderTile(Mmu& mmu, int tx, int ty, GpuStats& local);

    Kmd& kmd_;
    unsigned cores_;
    std::thread thread_;
    std::atomic<bool> running_{false};
    bool trace_ = false;

    State state_;
    Pass pass_;
    std::unordered_map<std::uint32_t, VsOut> vertexCache_;  // post-transform cache, per draw

    std::mutex statsMutex_;
    GpuStats stats_;
    std::vector<std::pair<std::uint32_t, std::uint64_t>> log_;
};

}  // namespace tgd
