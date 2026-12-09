#include "gpu.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace tgd {

Gpu::Gpu(Kmd& kmd, unsigned shaderCores) : kmd_(kmd), cores_(std::max(1u, shaderCores)) {}

Gpu::~Gpu() { stop(); }

void Gpu::start() {
    if (running_.exchange(true)) return;
    thread_ = std::thread([this] { run(); });
}

void Gpu::stop() {
    if (!running_.exchange(false)) return;
    kmd_.shutdown();
    if (thread_.joinable()) thread_.join();
}

GpuStats Gpu::stats() {
    std::lock_guard lock(statsMutex_);
    return stats_;
}

std::vector<std::pair<std::uint32_t, std::uint64_t>> Gpu::executionLog() {
    std::lock_guard lock(statsMutex_);
    return log_;
}

void Gpu::run() {
    Job job;
    while (kmd_.acquireJob(job)) {
        if (trace_)
            std::fprintf(stderr, "[gpu] start job: context %u fence %llu (%u words at VA 0x%llx)\n",
                         job.context, static_cast<unsigned long long>(job.fenceValue), job.commandWords,
                         static_cast<unsigned long long>(job.commandsVA));
        JobResult result = execute(job);
        {
            std::lock_guard lock(statsMutex_);
            ++stats_.jobs;
            log_.emplace_back(job.context, job.fenceValue);
        }
        kmd_.completeJob(job, result);  // the "job done" interrupt
    }
}

// ============================ command processor =============================

JobResult Gpu::execute(const Job& job) {
    JobResult result;
    Mmu mmu(kmd_.pageTable(), kmd_.vram());
    mmu.syncWithPageTable();
    state_ = State{};  // every job starts from reset state
    pass_ = Pass{};
    std::uint64_t packets = 0;

    auto fail = [&](const std::string& why) {
        result.faulted = true;
        result.faultReason = why;
    };

    std::uint32_t pc = 0;
    std::uint32_t payload[64];
    while (pc < job.commandWords && !result.faulted) {
        std::uint32_t header;
        if (!mmu.read32(job.commandsVA + GpuVA(pc) * 4, header)) {
            fail(mmu.faultReason());
            break;
        }
        Op op = headerOp(header);
        std::uint16_t n = headerWords(header);
        if (n > 64) {
            fail("malformed packet");
            break;
        }
        for (std::uint32_t i = 0; i < n; ++i)
            if (!mmu.read32(job.commandsVA + GpuVA(pc + 1 + i) * 4, payload[i])) {
                fail(mmu.faultReason());
                break;
            }
        if (result.faulted) break;
        pc += 1 + n;
        ++packets;

        const std::uint32_t* a = payload;
        switch (op) {
            case Op::Nop:
                break;
            case Op::SetPipeline:
                std::memcpy(state_.pipeline, a, sizeof state_.pipeline);
                state_.havePipeline = true;
                break;
            case Op::SetVertexBuffer:
                state_.vbVA = readVA(a);
                state_.vbSize = a[2];
                state_.vbStride = a[3];
                state_.haveVB = true;
                break;
            case Op::SetIndexBuffer:
                state_.ibVA = readVA(a);
                state_.ibCount = a[2];
                state_.haveIB = true;
                break;
            case Op::SetConstants:
                for (int i = 0; i < 16; ++i) state_.mvp.m[i / 4][i % 4] = bitsFloat(a[i]);
                for (int i = 0; i < 16; ++i) state_.model.m[i / 4][i % 4] = bitsFloat(a[16 + i]);
                state_.lightDir = normalize(Vec3{bitsFloat(a[32]), bitsFloat(a[33]), bitsFloat(a[34])});
                state_.ambient = bitsFloat(a[35]);
                break;
            case Op::SetRenderTarget:
            case Op::SetDepthTarget: {
                Target t{readVA(a), a[2], a[3]};
                auto& slot = op == Op::SetRenderTarget ? pass_.color : pass_.depth;
                if (!slot || !(*slot == t)) {
                    // New attachments mean a new render pass.
                    std::string why;
                    if (!endPass(why)) fail(why);
                    slot = t;
                }
                break;
            }
            case Op::ClearColor:
            case Op::ClearDepth: {
                // A clear before any geometry becomes the pass's load operation.
                // After geometry, the current pass has to finish first.
                std::string why;
                if (!pass_.prims.empty() && !endPass(why)) fail(why);
                if (op == Op::ClearColor) pass_.clearColor = a[0];
                else pass_.clearDepth = bitsFloat(a[0]);
                break;
            }
            case Op::DrawIndexed: {
                std::string why;
                if (!draw(mmu, a[0], a[1], static_cast<std::int32_t>(a[2]), why)) fail(why);
                break;
            }
            case Op::SignalFence: {
                // All rendering must land in memory before the fence says it did.
                std::string why;
                if (!endPass(why)) fail(why);
                break;
            }
            default:
                fail("invalid opcode reached the GPU");
        }
    }
    if (!result.faulted) {
        std::string why;
        if (!endPass(why)) fail(why);
    }

    std::lock_guard lock(statsMutex_);
    stats_.packets += packets;
    stats_.tlbHits += mmu.hits();
    stats_.tlbMisses += mmu.misses();
    return result;
}

// ============================ vertex processing =============================

bool Gpu::fetchVertex(Mmu& mmu, std::uint32_t index, VsOut& out) {
    auto it = vertexCache_.find(index);
    if (it != vertexCache_.end()) {
        out = it->second;
        std::lock_guard lock(statsMutex_);
        ++stats_.vertexCacheHits;
        return true;
    }
    float f[kVertexFloats];
    GpuVA base = state_.vbVA + GpuVA(index) * state_.vbStride;
    for (std::uint32_t i = 0; i < kVertexFloats; ++i) {
        std::uint32_t w;
        if (!mmu.read32(base + i * 4, w)) return false;
        f[i] = bitsFloat(w);
    }
    // The fixed "vertex shader": transform position and normal, pass the color.
    out.clip = state_.mvp * Vec4{f[0], f[1], f[2], 1.0f};
    out.normal = normalize(transformDir(state_.model, Vec3{f[3], f[4], f[5]}));
    out.color = Vec3{f[6], f[7], f[8]};
    vertexCache_[index] = out;
    std::lock_guard lock(statsMutex_);
    ++stats_.verticesShaded;
    return true;
}

bool Gpu::draw(Mmu& mmu, std::uint32_t count, std::uint32_t first, std::int32_t baseVertex,
               std::string& fault) {
    if (!state_.havePipeline || !state_.haveVB || !state_.haveIB || !pass_.color) {
        fault = "draw issued with incomplete state";
        return false;
    }
    if (state_.pipeline[1] && !pass_.depth) {
        fault = "depth test enabled without a depth target";
        return false;
    }
    {
        std::lock_guard lock(statsMutex_);
        ++stats_.draws;
    }
    beginPassIfNeeded();
    vertexCache_.clear();

    for (std::uint32_t t = 0; t + 3 <= count; t += 3) {
        VsOut v[3];
        for (int k = 0; k < 3; ++k) {
            std::uint32_t idx;
            if (!mmu.read32(state_.ibVA + GpuVA(first + t + k) * 4, idx)) {
                fault = mmu.faultReason() + " while reading the index buffer";
                return false;
            }
            std::uint32_t vertex = static_cast<std::uint32_t>(static_cast<std::int64_t>(idx) + baseVertex);
            if (!fetchVertex(mmu, vertex, v[k])) {
                fault = mmu.faultReason() + " while fetching vertex " + std::to_string(vertex);
                return false;
            }
        }
        emitTriangle(v[0], v[1], v[2]);
    }
    return true;
}

// Clips against the near plane (z >= 0 in Direct3D clip space), which also
// guarantees w > 0 for the perspective divide. Other planes are handled by
// clamping the bounding box to the render target.
void Gpu::emitTriangle(const VsOut& a, const VsOut& b, const VsOut& c) {
    {
        std::lock_guard lock(statsMutex_);
        ++stats_.trianglesIn;
    }
    const VsOut* in[3] = {&a, &b, &c};
    VsOut poly[4];
    int n = 0;
    for (int i = 0; i < 3; ++i) {
        const VsOut& p = *in[i];
        const VsOut& q = *in[(i + 1) % 3];
        bool pIn = p.clip.z >= 0, qIn = q.clip.z >= 0;
        if (pIn) poly[n++] = p;
        if (pIn != qIn) {
            float t = p.clip.z / (p.clip.z - q.clip.z);
            VsOut r;
            r.clip = lerp(p.clip, q.clip, t);
            r.color = p.color + (q.color - p.color) * t;
            r.normal = p.normal + (q.normal - p.normal) * t;
            poly[n++] = r;
        }
    }
    if (n < 3) {
        std::lock_guard lock(statsMutex_);
        ++stats_.trianglesCulled;
        return;
    }
    if (n == 4) {
        std::lock_guard lock(statsMutex_);
        ++stats_.trianglesNearClipped;
    }

    const Target& rt = *pass_.color;
    auto toScreen = [&](const VsOut& v) {
        ScreenVertex s;
        s.invW = 1.0f / v.clip.w;
        s.x = (v.clip.x * s.invW * 0.5f + 0.5f) * rt.width;
        s.y = (0.5f - v.clip.y * s.invW * 0.5f) * rt.height;
        s.z = v.clip.z * s.invW;
        s.colorOverW = v.color * s.invW;
        s.normalOverW = v.normal * s.invW;
        return s;
    };
    for (int i = 1; i + 1 < n; ++i) {  // triangle fan over the clipped polygon
        Primitive p;
        p.v[0] = toScreen(poly[0]);
        p.v[1] = toScreen(poly[i]);
        p.v[2] = toScreen(poly[i + 1]);
        p.depthTest = state_.pipeline[1] != 0;
        p.depthWrite = state_.pipeline[2] != 0;
        p.shading = static_cast<Shading>(state_.pipeline[3]);
        p.lightDir = state_.lightDir;
        p.ambient = state_.ambient;
        if (!setupPrimitive(p, static_cast<CullMode>(state_.pipeline[0]), rt.width, rt.height)) {
            std::lock_guard lock(statsMutex_);
            ++stats_.trianglesCulled;
            continue;
        }
        binPrimitive(p);
    }
}

// =============================== tiling =====================================

void Gpu::beginPassIfNeeded() {
    if (!pass_.bins.empty()) return;
    pass_.tilesX = static_cast<int>((pass_.color->width + kTileSize - 1) / kTileSize);
    pass_.tilesY = static_cast<int>((pass_.color->height + kTileSize - 1) / kTileSize);
    pass_.bins.assign(static_cast<std::size_t>(pass_.tilesX * pass_.tilesY), {});
}

void Gpu::binPrimitive(Primitive& p) {
    std::uint32_t id = static_cast<std::uint32_t>(pass_.prims.size());
    pass_.prims.push_back(p);
    std::uint64_t entries = 0;
    for (int ty = p.minY / kTileSize; ty <= p.maxY / kTileSize; ++ty)
        for (int tx = p.minX / kTileSize; tx <= p.maxX / kTileSize; ++tx) {
            pass_.bins[static_cast<std::size_t>(ty * pass_.tilesX + tx)].push_back(id);
            ++entries;
        }
    std::lock_guard lock(statsMutex_);
    stats_.tileBinEntries += entries;
}

namespace {
std::uint32_t packColor(Vec3 c) {
    auto ch = [](float v) {
        return static_cast<std::uint32_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
    };
    return ch(c.x) | (ch(c.y) << 8) | (ch(c.z) << 16) | (0xFFu << 24);
}
}  // namespace

// Renders one tile entirely in local "tile memory", then writes it out once.
void Gpu::renderTile(Mmu& mmu, int tx, int ty, GpuStats& local) {
    const Target& rt = *pass_.color;
    const int x0 = tx * kTileSize, y0 = ty * kTileSize;
    const int x1 = std::min<int>(x0 + kTileSize, static_cast<int>(rt.width)) - 1;
    const int y1 = std::min<int>(y0 + kTileSize, static_cast<int>(rt.height)) - 1;
    std::uint32_t color[kTileSize][kTileSize];
    float depth[kTileSize][kTileSize];
    // A depth buffer of another size (left bound from an earlier pass) is ignored.
    const bool hasDepth = pass_.depth && pass_.depth->width == rt.width && pass_.depth->height == rt.height;

    // Load operation: either the clear value (free) or the previous contents.
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) {
            auto& c = color[y - y0][x - x0];
            auto& d = depth[y - y0][x - x0];
            if (pass_.clearColor) {
                c = *pass_.clearColor;
            } else {
                mmu.read32(rt.va + (GpuVA(y) * rt.width + x) * 4, c);
                local.bytesLoaded += 4;
            }
            d = 1.0f;
            if (hasDepth) {
                if (pass_.clearDepth) {
                    d = *pass_.clearDepth;
                } else {
                    std::uint32_t w = 0;
                    mmu.read32(pass_.depth->va + (GpuVA(y) * pass_.depth->width + x) * 4, w);
                    d = bitsFloat(w);
                    local.bytesLoaded += 4;
                }
            }
        }

    // Primitives are processed in submission order, so blending-free results
    // match an immediate-mode GPU exactly.
    for (std::uint32_t id : pass_.bins[static_cast<std::size_t>(ty * pass_.tilesX + tx)]) {
        const Primitive& p = pass_.prims[id];
        rasterize(p, x0, y0, x1, y1, [&](int x, int y, float b0, float b1, float b2) {
            float z = b0 * p.v[0].z + b1 * p.v[1].z + b2 * p.v[2].z;
            float& dz = depth[y - y0][x - x0];
            if (p.depthTest && !(z < dz)) {
                ++local.fragmentsDepthRejected;
                return;
            }
            // Perspective-correct attributes: interpolate a/w and 1/w, then divide.
            float invW = b0 * p.v[0].invW + b1 * p.v[1].invW + b2 * p.v[2].invW;
            float wInv = 1.0f / invW;
            Vec3 c = (p.v[0].colorOverW * b0 + p.v[1].colorOverW * b1 + p.v[2].colorOverW * b2) * wInv;
            if (p.shading == Shading::Lambert) {
                Vec3 nrm = normalize((p.v[0].normalOverW * b0 + p.v[1].normalOverW * b1 +
                                      p.v[2].normalOverW * b2) * wInv);
                float diffuse = std::max(0.0f, -dot(nrm, p.lightDir));
                c = c * (p.ambient + (1.0f - p.ambient) * diffuse);
            }
            color[y - y0][x - x0] = packColor(c);
            if (p.depthWrite) dz = z;
            ++local.fragmentsShaded;
        });
    }

    // Store operation: one write per pixel, however many triangles covered it.
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) {
            mmu.write32(rt.va + (GpuVA(y) * rt.width + x) * 4, color[y - y0][x - x0]);
            local.bytesWritten += 4;
            if (hasDepth) {
                mmu.write32(pass_.depth->va + (GpuVA(y) * pass_.depth->width + x) * 4,
                            floatBits(depth[y - y0][x - x0]));
                local.bytesWritten += 4;
            }
        }
    ++local.tilesRendered;
}

bool Gpu::endPass(std::string& fault) {
    if (!pass_.color) return true;
    if (pass_.prims.empty() && !pass_.clearColor && !pass_.clearDepth) return true;
    beginPassIfNeeded();

    const int tiles = pass_.tilesX * pass_.tilesY;
    std::atomic<int> next{0};
    std::mutex faultMutex;
    std::vector<GpuStats> perCore(cores_);
    std::vector<std::thread> workers;
    for (unsigned c = 0; c < cores_; ++c) {
        workers.emplace_back([&, c] {
            Mmu mmu(kmd_.pageTable(), kmd_.vram());  // each core has its own TLB
            for (int t = next.fetch_add(1); t < tiles; t = next.fetch_add(1)) {
                renderTile(mmu, t % pass_.tilesX, t / pass_.tilesX, perCore[c]);
                if (mmu.faulted()) {
                    std::lock_guard lock(faultMutex);
                    if (fault.empty()) fault = mmu.faultReason() + " while writing the render target";
                    break;
                }
            }
            perCore[c].tlbHits += mmu.hits();
            perCore[c].tlbMisses += mmu.misses();
        });
    }
    for (auto& w : workers) w.join();

    {
        std::lock_guard lock(statsMutex_);
        ++stats_.renderPasses;
        if (pass_.clearColor) ++stats_.clearsAsLoadOp;
        if (pass_.clearDepth) ++stats_.clearsAsLoadOp;
        for (const auto& s : perCore) {
            stats_.tilesRendered += s.tilesRendered;
            stats_.fragmentsShaded += s.fragmentsShaded;
            stats_.fragmentsDepthRejected += s.fragmentsDepthRejected;
            stats_.bytesWritten += s.bytesWritten;
            stats_.bytesLoaded += s.bytesLoaded;
            stats_.tlbHits += s.tlbHits;
            stats_.tlbMisses += s.tlbMisses;
        }
    }
    if (trace_)
        std::fprintf(stderr, "[gpu] render pass resolved: %zu triangles over %d tiles\n",
                     pass_.prims.size(), tiles);

    // The attachments stay bound; only the per-pass work is reset.
    pass_.prims.clear();
    pass_.bins.clear();
    pass_.clearColor.reset();
    pass_.clearDepth.reset();
    return fault.empty();
}

}  // namespace tgd
