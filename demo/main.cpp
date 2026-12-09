// Renders a small scene through the whole stack:
//   application -> user-mode driver -> kernel-mode driver -> simulated GPU
// and writes each frame as a PNG.
//
//   tgd_demo [--frames N] [--trace] [--fault] [--out DIR]
//
// --trace prints what each layer does. --fault ends the run with a draw that
// indexes far past its vertex buffer, to show a GPU page fault being caught
// by the MMU and turned into a context reset by the kernel driver.

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

#include "../src/common/image.h"
#include "../src/gpu/gpu.h"
#include "../src/umd/umd.h"
#include "meshes.h"

using namespace tgd;

namespace {

struct GpuMesh {
    Buffer vb, ib;
    std::uint32_t indexCount = 0;
};

GpuMesh upload(Device& dev, const demo::Mesh& m) {
    GpuMesh g;
    g.vb = dev.createBuffer(m.vertices.size() * sizeof(Vertex), m.vertices.data());
    g.ib = dev.createBuffer(m.indices.size() * 4, m.indices.data());
    g.indexCount = static_cast<std::uint32_t>(m.indices.size());
    return g;
}

void drawMesh(Context& ctx, const GpuMesh& mesh, const Mat4& viewProj, const Mat4& model) {
    Constants c;
    c.model = model;
    c.mvp = viewProj * model;
    c.lightDir = normalize(Vec3{-0.4f, -1.0f, 0.6f});
    c.ambient = 0.25f;
    ctx.setVertexBuffer(mesh.vb);
    ctx.setIndexBuffer(mesh.ib);
    ctx.setConstants(c);
    ctx.drawIndexed(mesh.indexCount);
}

}  // namespace

int main(int argc, char** argv) {
    int frames = 3;
    bool trace = false, fault = false;
    std::string outDir = ".";
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--trace")) trace = true;
        else if (!std::strcmp(argv[i], "--fault")) fault = true;
        else if (!std::strcmp(argv[i], "--frames") && i + 1 < argc) frames = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) outDir = argv[++i];
        else {
            std::fprintf(stderr, "usage: %s [--frames N] [--trace] [--fault] [--out DIR]\n", argv[0]);
            return 2;
        }
    }

    const std::uint32_t W = 640, H = 480;
    VideoMemory vram(64u << 20);  // 64 MiB of "video memory"
    Kmd kmd(vram);
    Gpu gpu(kmd, /*shaderCores=*/4);
    kmd.setTrace(trace);
    gpu.setTrace(trace);
    gpu.start();

    Device dev(kmd);
    auto ctx = dev.createContext();

    GpuMesh floor = upload(dev, demo::floorGrid(12, 12.0f));
    GpuMesh box = upload(dev, demo::cube({0.90f, 0.35f, 0.25f}));
    GpuMesh ball = upload(dev, demo::sphere({0.25f, 0.65f, 0.95f}));

    // Two color buffers, like a swap chain: the GPU can render frame N+1 while
    // the CPU reads back frame N.
    Texture color[2] = {dev.createTexture(W, H, Format::RGBA8), dev.createTexture(W, H, Format::RGBA8)};
    Texture depth = dev.createTexture(W, H, Format::D32Float);
    Fence inFlight[2];

    PipelineDesc lit;  // back-face culling, depth test, Lambert lighting
    PipelineDesc floorPipe = lit;
    floorPipe.cull = CullMode::None;

    Mat4 proj = perspectiveLH(0.9f, float(W) / H, 0.1f, 50.0f);
    auto start = std::chrono::steady_clock::now();
    std::vector<std::uint32_t> pixels;

    for (int f = 0; f < frames + 1; ++f) {
        if (f < frames) {
            int slot = f % 2;
            float t = f * 0.35f;
            Mat4 view = lookAtLH({std::sin(t) * 6.0f, 3.2f, -std::cos(t) * 6.0f}, {0, 0.6f, 0}, {0, 1, 0});
            Mat4 vp = proj * view;

            ctx->setRenderTargets(&color[slot], &depth);
            ctx->clearColor(0.07f, 0.08f, 0.12f);
            ctx->clearDepth(1.0f);
            ctx->setPipeline(floorPipe);
            drawMesh(*ctx, floor, vp, Mat4::identity());
            ctx->setPipeline(lit);
            drawMesh(*ctx, box, vp, translation(-1.3f, 0.75f, 0.4f) * rotationY(0.6f + t) * scaling(1.5f));
            drawMesh(*ctx, ball, vp, translation(1.3f, 0.8f, -0.3f) * scaling(1.6f));
            drawMesh(*ctx, box, vp, translation(0.2f, 0.35f, -1.8f) * rotationY(-t) * scaling(0.7f));
            ctx->setPipeline(lit);  // redundant on purpose: the UMD filters it out

            SubmitResult r = ctx->flush();
            if (r.status != SubmitStatus::Ok) {
                std::fprintf(stderr, "submit failed: %s\n", r.error.c_str());
                return 1;
            }
            inFlight[slot] = r.fence;
            if (f == 0) {
                std::ofstream dump(outDir + "/frame0.cmdbuf", std::ios::binary);
                const auto& w = ctx->lastSubmittedWords();
                dump.write(reinterpret_cast<const char*>(w.data()), static_cast<std::streamsize>(w.size() * 4));
            }
        }
        // Read back the previous frame once its fence has passed.
        if (f >= 1) {
            int prev = (f - 1) % 2;
            ctx->wait(inFlight[prev]);
            dev.readback(color[prev], pixels);
            std::string path = outDir + "/frame" + std::to_string(f - 1) + ".png";
            writePng(path, pixels, W, H);
            std::printf("wrote %s\n", path.c_str());
        }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

    if (fault) {
        std::printf("\n-- fault injection: drawing with an index far past the vertex buffer --\n");
        std::uint32_t bad[3] = {0, 1, 5000000};
        Buffer badIb = dev.createBuffer(sizeof bad, bad);
        ctx->setRenderTargets(&color[0], &depth);
        ctx->setPipeline(lit);
        ctx->setVertexBuffer(box.vb);
        ctx->setIndexBuffer(badIb);
        ctx->drawIndexed(3);
        SubmitResult r = ctx->flush();
        ctx->wait(r.fence);
        std::string reason;
        if (kmd.contextLost(ctx->id(), &reason)) {
            std::printf("context %u was reset by the kernel driver: %s\n", ctx->id(), reason.c_str());
            SubmitResult again = ctx->flush();
            ctx->drawIndexed(3);
            again = ctx->flush();
            std::printf("next submit on that context: %s\n",
                        again.status == SubmitStatus::ContextLost ? "rejected (context lost)" : "accepted");
        }
    }

    gpu.stop();
    const UmdStats& u = ctx->stats();
    GpuStats g = gpu.stats();
    KmdStats k = kmd.stats();
    std::printf("\n%d frames of %ux%u in %.1f ms\n", frames, W, H, ms);
    std::printf("\n[user-mode driver]\n");
    std::printf("  draws %llu (dropped %llu), packets %llu, redundant state packets skipped %llu\n",
                (unsigned long long)u.draws, (unsigned long long)u.drawsDropped, (unsigned long long)u.packets,
                (unsigned long long)u.redundantStateSkipped);
    std::printf("  %llu submissions, %llu command words\n", (unsigned long long)u.submissions,
                (unsigned long long)u.wordsSubmitted);
    std::printf("[kernel-mode driver]\n");
    std::printf("  submissions %llu (rejected %llu), jobs completed %llu, GPU faults %llu, deferred frees %llu\n",
                (unsigned long long)k.submissions, (unsigned long long)k.rejected,
                (unsigned long long)k.jobsCompleted, (unsigned long long)k.gpuFaults,
                (unsigned long long)k.deferredFrees);
    std::printf("[gpu]\n");
    std::printf("  packets %llu, draws %llu, vertices shaded %llu (post-transform cache hits %llu)\n",
                (unsigned long long)g.packets, (unsigned long long)g.draws,
                (unsigned long long)g.verticesShaded, (unsigned long long)g.vertexCacheHits);
    std::printf("  triangles %llu: culled %llu, near-clipped %llu, tile bin entries %llu\n",
                (unsigned long long)g.trianglesIn, (unsigned long long)g.trianglesCulled,
                (unsigned long long)g.trianglesNearClipped, (unsigned long long)g.tileBinEntries);
    std::printf("  render passes %llu, tiles %llu, fragments shaded %llu, depth-rejected %llu\n",
                (unsigned long long)g.renderPasses, (unsigned long long)g.tilesRendered,
                (unsigned long long)g.fragmentsShaded, (unsigned long long)g.fragmentsDepthRejected);
    std::printf("  memory: %.2f MB written, %.2f MB loaded, %llu clears done as tile load ops\n",
                g.bytesWritten / 1e6, g.bytesLoaded / 1e6, (unsigned long long)g.clearsAsLoadOp);
    double tlb = g.tlbHits + g.tlbMisses ? 100.0 * g.tlbHits / double(g.tlbHits + g.tlbMisses) : 0;
    std::printf("  MMU: %llu translations, TLB hit rate %.2f%%\n",
                (unsigned long long)(g.tlbHits + g.tlbMisses), tlb);
    return 0;
}
