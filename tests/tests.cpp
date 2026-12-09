// Tests for every layer. No framework: each test is a function, CHECK records
// failures, and main() prints a summary and returns non-zero on any failure.

#include <cstdio>
#include <functional>
#include <set>
#include <string>
#include <vector>

#include "../src/gpu/gpu.h"
#include "../src/umd/umd.h"

using namespace tgd;

static int g_failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::printf("    FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

namespace {

// A full stack in one object: video memory, kernel driver, GPU and device.
struct Stack {
    VideoMemory vram{16u << 20};
    Kmd kmd;
    Gpu gpu;
    Device dev;
    explicit Stack(std::uint32_t ring = 4, bool startGpu = true) : kmd(vram, ring), gpu(kmd, 2), dev(kmd) {
        if (startGpu) gpu.start();
    }
};

// One triangle covering the whole viewport (in clip space), red, unlit.
Buffer fullscreenTriangle(Device& dev, Vec3 color, float z = 0.5f) {
    Vertex v[3] = {{{-1, -1, z}, {0, 0, -1}, color}, {{-1, 3, z}, {0, 0, -1}, color},
                   {{3, -1, z}, {0, 0, -1}, color}};
    return dev.createBuffer(sizeof v, v);
}

PipelineDesc unlit(bool depth = false) {
    PipelineDesc p;
    p.cull = CullMode::None;
    p.depthTest = p.depthWrite = depth;
    p.shading = Shading::Unlit;
    return p;
}

// ------------------------------ memory -------------------------------------

void testBuddyAllocator() {
    BuddyAllocator b(64);
    CHECK(b.freePages() == 64);
    auto a = b.allocate(0), c = b.allocate(3), d = b.allocate(2);
    CHECK(a >= 0 && c >= 0 && d >= 0);
    CHECK(b.freePages() == 64 - 1 - 8 - 4);
    CHECK(b.allocate(7) < 0);  // 128 pages never fit
    b.free(static_cast<std::uint32_t>(a), 0);
    b.free(static_cast<std::uint32_t>(c), 3);
    b.free(static_cast<std::uint32_t>(d), 2);
    // Everything merged back into the single original block.
    CHECK(b.freePages() == 64);
    CHECK(b.largestFreeOrder() == 6);
}

void testPageTable() {
    PageTable pt;
    pt.map(0x10000000, 42, false);
    Pte e = pt.walk(0x10000123);
    CHECK((e & kPteValid) && (e & kPtePfnMask) == 42 && !(e & kPteWritable));
    CHECK(pt.walk(0x10001000) == 0);  // neighbouring page untouched
    auto g = pt.generation();
    pt.unmap(0x10000000);
    CHECK(pt.walk(0x10000000) == 0);
    CHECK(pt.generation() == g + 1);
}

void testAllocationsAndGuardPages() {
    Stack s(4, false);
    auto a = s.kmd.allocate(300 * kPageSize, false);  // split into 256 + 32 + 8 + 4 pages
    auto b = s.kmd.allocate(10, true);
    CHECK(a && b);
    Mmu mmu(s.kmd.pageTable(), s.kmd.vram());
    CHECK(mmu.translate(a->va + 299 * kPageSize, false) != nullptr);
    CHECK(mmu.translate(a->va + 300 * kPageSize, false) == nullptr);  // guard page
    CHECK(mmu.faultReason().find("unmapped") != std::string::npos);
    Mmu mmu2(s.kmd.pageTable(), s.kmd.vram());
    CHECK(mmu2.translate(a->va, true) == nullptr);  // read-only to the GPU
    CHECK(mmu2.faultReason().find("read-only") != std::string::npos);
    // CPU writes cross page boundaries correctly.
    std::vector<std::uint8_t> in(3 * kPageSize), out(in.size());
    for (std::size_t i = 0; i < in.size(); ++i) in[i] = static_cast<std::uint8_t>(i * 7);
    s.kmd.cpuWrite(a->handle, 100, in.data(), in.size());
    s.kmd.cpuRead(a->handle, 100, out.data(), out.size());
    CHECK(in == out);
    std::uint32_t before = s.kmd.freePages();
    s.kmd.free(a->handle);
    CHECK(s.kmd.freePages() == before + 300);
}

// --------------------------- command buffers --------------------------------

void testPacketEncoding() {
    CommandBuffer cb;
    cb.begin(Op::DrawIndexed);
    cb.u32(36);
    cb.u32(6);
    cb.i32(-2);
    const auto& w = cb.words();
    CHECK(w.size() == 4);
    CHECK(headerOp(w[0]) == Op::DrawIndexed && headerWords(w[0]) == 3);
    CHECK(static_cast<std::int32_t>(w[3]) == -2);
    CHECK(describePacket(w.data()) == "DRAW_INDEXED count=36 first=6 baseVertex=-2");
}

// ---------------------------- user-mode driver ------------------------------

void testRedundantStateIsFiltered() {
    Stack s;
    auto ctx = s.dev.createContext();
    ctx->setDebugLayer(false);
    Texture rt = s.dev.createTexture(32, 32, Format::RGBA8);
    Buffer vb = fullscreenTriangle(s.dev, {1, 0, 0});
    std::uint32_t idx[3] = {0, 1, 2};
    Buffer ib = s.dev.createBuffer(sizeof idx, idx);
    ctx->setRenderTargets(&rt, nullptr);
    ctx->setConstants(Constants{});
    ctx->setVertexBuffer(vb);
    ctx->setIndexBuffer(ib);
    for (int i = 0; i < 5; ++i) {
        ctx->setPipeline(unlit());  // same state every time
        ctx->drawIndexed(3);
    }
    // 5 state packets on the first draw, then only the draws themselves.
    CHECK(ctx->stats().packets == 5 + 5);
    CHECK(ctx->stats().redundantStateSkipped == 4 * 5);
    CHECK(ctx->flush().status == SubmitStatus::Ok);
}

void testDebugLayerDropsBadDraws() {
    Stack s;
    auto ctx = s.dev.createContext();
    ctx->setDebugLayer(false);
    Texture rt = s.dev.createTexture(8, 8, Format::RGBA8);
    std::uint32_t idx[3] = {0, 1, 2};
    Buffer ib = s.dev.createBuffer(sizeof idx, idx);
    ctx->setRenderTargets(&rt, nullptr);
    ctx->setPipeline(unlit());
    ctx->setConstants(Constants{});
    ctx->setIndexBuffer(ib);
    ctx->drawIndexed(3);  // no vertex buffer
    CHECK(ctx->stats().drawsDropped == 1);
    CHECK(ctx->errors().back().find("vertex buffer") != std::string::npos);
    Buffer vb = fullscreenTriangle(s.dev, {1, 1, 1});
    ctx->setVertexBuffer(vb);
    ctx->drawIndexed(6);  // past the 3-entry index buffer
    CHECK(ctx->stats().drawsDropped == 2);
    ctx->setPipeline(unlit(true));
    ctx->drawIndexed(3);  // depth test without a depth target
    CHECK(ctx->stats().drawsDropped == 3);
    CHECK(ctx->stats().packets == 0);  // nothing reached the command buffer
}

// --------------------------- kernel-mode driver -----------------------------

void testKmdRejectsBadCommandBuffers() {
    Stack s;
    std::uint32_t c = s.kmd.createContext(0);
    auto buf = s.kmd.allocate(64, false);

    CommandBuffer unmapped;
    unmapped.begin(Op::SetVertexBuffer);
    unmapped.va(0xDEAD0000);
    unmapped.u32(64);
    unmapped.u32(36);
    auto r = s.kmd.submit(c, unmapped.words());
    CHECK(r.status == SubmitStatus::Rejected && r.error.find("not inside") != std::string::npos);

    CommandBuffer overrun;
    overrun.begin(Op::SetIndexBuffer);
    overrun.va(buf->va);
    overrun.u32(1000);  // 4000 bytes from a 64-byte allocation
    r = s.kmd.submit(c, overrun.words());
    CHECK(r.status == SubmitStatus::Rejected && r.error.find("past the end") != std::string::npos);

    CommandBuffer readOnlyTarget;
    readOnlyTarget.begin(Op::SetRenderTarget);
    readOnlyTarget.va(buf->va);
    readOnlyTarget.u32(2);
    readOnlyTarget.u32(2);
    r = s.kmd.submit(c, readOnlyTarget.words());
    CHECK(r.status == SubmitStatus::Rejected && r.error.find("not GPU-writable") != std::string::npos);

    CommandBuffer forged;
    forged.begin(Op::SignalFence);
    forged.u32(c);
    forged.va(999);
    r = s.kmd.submit(c, forged.words());
    CHECK(r.status == SubmitStatus::Rejected && r.error.find("reserved") != std::string::npos);

    std::vector<std::uint32_t> badLength = {makeHeader(Op::ClearColor) + (5u << 16), 0};
    r = s.kmd.submit(c, badLength);
    CHECK(r.status == SubmitStatus::Rejected);

    s.kmd.free(buf->handle);
    CommandBuffer useAfterFree;
    useAfterFree.begin(Op::SetIndexBuffer);
    useAfterFree.va(buf->va);
    useAfterFree.u32(1);
    r = s.kmd.submit(c, useAfterFree.words());
    CHECK(r.status == SubmitStatus::Rejected);
    CHECK(s.kmd.stats().rejected == 6);
}

void testFencesCompleteInOrder() {
    Stack s;
    std::uint32_t c = s.kmd.createContext(0);
    std::vector<Fence> fences;
    for (int i = 0; i < 10; ++i) {
        CommandBuffer nop;
        nop.begin(Op::Nop);
        fences.push_back(s.kmd.submit(c, nop.words()).fence);
    }
    for (std::size_t i = 1; i < fences.size(); ++i) CHECK(fences[i].value == fences[i - 1].value + 1);
    s.kmd.wait(fences.back());
    for (const Fence& f : fences) CHECK(s.kmd.isComplete(f));
}

void testSchedulerPriority() {
    Stack s(/*ring=*/1, /*startGpu=*/false);  // GPU parked so the queues fill up
    std::uint32_t low = s.kmd.createContext(0), high = s.kmd.createContext(10);
    CommandBuffer nop;
    nop.begin(Op::Nop);
    s.kmd.submit(low, nop.words());  // goes straight into the one ring slot
    s.kmd.submit(low, nop.words());
    s.kmd.submit(low, nop.words());
    s.kmd.submit(high, nop.words());
    Fence last = s.kmd.submit(high, nop.words()).fence;
    s.gpu.start();
    s.kmd.wait(last);
    s.kmd.wait({low, 3});
    auto log = s.gpu.executionLog();
    std::vector<std::uint32_t> order;
    for (auto [ctx, fence] : log) order.push_back(ctx);
    // The first low job was already on the hardware; then high priority wins.
    CHECK((order == std::vector<std::uint32_t>{low, high, high, low, low}));
}

void testDeferredFree() {
    Stack s(4, false);
    std::uint32_t c = s.kmd.createContext(0);
    auto a = s.kmd.allocate(8 * kPageSize, false);
    CommandBuffer cb;
    cb.begin(Op::SetIndexBuffer);
    cb.va(a->va);
    cb.u32(4);
    Fence f = s.kmd.submit(c, cb.words()).fence;
    std::uint32_t before = s.kmd.freePages();
    s.kmd.free(a->handle);  // GPU has not run the job yet
    CHECK(s.kmd.freePages() == before);
    CHECK(s.kmd.stats().deferredFrees == 1);
    s.gpu.start();
    s.kmd.wait(f);
    CHECK(s.kmd.freePages() > before);
}

// ------------------------------- rasterizer ---------------------------------

// Two triangles sharing a diagonal must cover every pixel of the square
// exactly once: that is what the top-left fill rule is for.
void testTopLeftFillRule() {
    for (float off : {0.0f, 0.5f, 0.25f}) {
        std::vector<int> hits(32 * 32, 0);
        auto run = [&](ScreenVertex a, ScreenVertex b, ScreenVertex c) {
            Primitive p;
            p.v[0] = a;
            p.v[1] = b;
            p.v[2] = c;
            if (setupPrimitive(p, CullMode::None, 32, 32))
                rasterize(p, 0, 0, 31, 31, [&](int x, int y, float, float, float) { ++hits[y * 32 + x]; });
        };
        auto sv = [](float x, float y) {
            ScreenVertex v;
            v.x = x;
            v.y = y;
            return v;
        };
        float lo = 4 + off, hi = 28 + off;
        run(sv(lo, lo), sv(hi, lo), sv(hi, hi));
        run(sv(lo, lo), sv(hi, hi), sv(lo, hi));
        int once = 0, twice = 0;
        for (int h : hits) {
            once += h == 1;
            twice += h > 1;
        }
        CHECK(twice == 0);
        CHECK(once == 24 * 24);
    }
}

void testBackFaceCulling() {
    Primitive cw, ccw;
    cw.v[0].x = 0; cw.v[0].y = 0;
    cw.v[1].x = 10; cw.v[1].y = 0;
    cw.v[2].x = 0; cw.v[2].y = 10;
    ccw = cw;
    std::swap(ccw.v[1], ccw.v[2]);
    CHECK(setupPrimitive(cw, CullMode::Back, 16, 16));  // clockwise on screen = front
    CHECK(!setupPrimitive(ccw, CullMode::Back, 16, 16));
    CHECK(setupPrimitive(ccw, CullMode::Front, 16, 16));
}

// ------------------------------- end to end ---------------------------------

void testEndToEndDepthTest() {
    Stack s;
    auto ctx = s.dev.createContext();
    Texture rt = s.dev.createTexture(40, 30, Format::RGBA8);  // not a multiple of the tile size
    Texture dt = s.dev.createTexture(40, 30, Format::D32Float);
    Buffer nearRed = fullscreenTriangle(s.dev, {1, 0, 0}, 0.3f);
    Buffer farBlue = fullscreenTriangle(s.dev, {0, 0, 1}, 0.7f);
    std::uint32_t idx[3] = {0, 1, 2};
    Buffer ib = s.dev.createBuffer(sizeof idx, idx);

    ctx->setRenderTargets(&rt, &dt);
    ctx->clearColor(0, 1, 0);
    ctx->clearDepth(1.0f);
    ctx->setPipeline(unlit(true));
    ctx->setConstants(Constants{});
    ctx->setIndexBuffer(ib);
    ctx->setVertexBuffer(nearRed);
    ctx->drawIndexed(3);
    ctx->setVertexBuffer(farBlue);  // drawn second but further away
    ctx->drawIndexed(3);
    SubmitResult r = ctx->flush();
    CHECK(r.status == SubmitStatus::Ok);
    ctx->wait(r.fence);

    std::vector<std::uint32_t> px;
    s.dev.readback(rt, px);
    int red = 0;
    for (std::uint32_t p : px) red += (p == 0xFF0000FFu);
    CHECK(red == 40 * 30);
    GpuStats g = s.gpu.stats();
    CHECK(g.fragmentsDepthRejected == 40 * 30);
    CHECK(g.clearsAsLoadOp == 2);
    CHECK(g.bytesLoaded == 0);  // clears never touched memory
}

void testGpuFaultResetsContext() {
    Stack s;
    auto ctx = s.dev.createContext();
    auto other = s.dev.createContext();
    Texture rt = s.dev.createTexture(16, 16, Format::RGBA8);
    Buffer vb = fullscreenTriangle(s.dev, {1, 1, 1});
    std::uint32_t bad[3] = {0, 1, 1000000};  // indexes far past the vertex buffer
    Buffer ib = s.dev.createBuffer(sizeof bad, bad);
    ctx->setRenderTargets(&rt, nullptr);
    ctx->setPipeline(unlit());
    ctx->setConstants(Constants{});
    ctx->setVertexBuffer(vb);
    ctx->setIndexBuffer(ib);
    ctx->drawIndexed(3);
    SubmitResult r = ctx->flush();
    CHECK(r.status == SubmitStatus::Ok);  // indices are data: only the GPU can catch this
    ctx->wait(r.fence);                   // and the fence still signals
    std::string why;
    CHECK(s.kmd.contextLost(ctx->id(), &why));
    CHECK(why.find("page fault") != std::string::npos);
    ctx->clearColor(0, 0, 0);
    CHECK(ctx->flush().status == SubmitStatus::ContextLost);
    // Other contexts keep working.
    other->setRenderTargets(&rt, nullptr);
    other->clearColor(1, 1, 1);
    SubmitResult ok = other->flush();
    CHECK(ok.status == SubmitStatus::Ok);
    other->wait(ok.fence);
    CHECK(!s.kmd.contextLost(other->id()));
}

}  // namespace

int main() {
    std::vector<std::pair<const char*, std::function<void()>>> tests = {
        {"buddy allocator split and merge", testBuddyAllocator},
        {"page table map, walk, unmap", testPageTable},
        {"allocations, guard pages, permissions", testAllocationsAndGuardPages},
        {"packet encoding", testPacketEncoding},
        {"UMD filters redundant state", testRedundantStateIsFiltered},
        {"UMD debug layer drops invalid draws", testDebugLayerDropsBadDraws},
        {"KMD rejects bad command buffers", testKmdRejectsBadCommandBuffers},
        {"fences complete in order", testFencesCompleteInOrder},
        {"scheduler honours priority", testSchedulerPriority},
        {"free is deferred until the GPU is done", testDeferredFree},
        {"top-left fill rule", testTopLeftFillRule},
        {"back-face culling", testBackFaceCulling},
        {"end to end: depth test and load-op clears", testEndToEndDepthTest},
        {"GPU page fault resets only that context", testGpuFaultResetsContext},
    };
    for (auto& [name, fn] : tests) {
        int before = g_failures;
        fn();
        std::printf("%s %s\n", g_failures == before ? "[ ok ]" : "[FAIL]", name);
    }
    std::printf("\n%zu tests, %d failed checks\n", tests.size(), g_failures);
    return g_failures == 0 ? 0 : 1;
}
