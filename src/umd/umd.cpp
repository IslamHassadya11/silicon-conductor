#include "umd.h"

#include <cstdio>
#include <stdexcept>

namespace tgd {

// ================================== Device ==================================

Buffer Device::createBuffer(std::uint64_t size, const void* data) {
    auto a = kmd_.allocate(size, /*gpuWritable=*/false);
    if (!a) throw std::runtime_error("out of video memory");
    if (data) kmd_.cpuWrite(a->handle, 0, data, size);
    return Buffer{a->handle, a->va, size};
}

Texture Device::createTexture(std::uint32_t width, std::uint32_t height, Format format) {
    auto a = kmd_.allocate(std::uint64_t(width) * height * 4, /*gpuWritable=*/true);
    if (!a) throw std::runtime_error("out of video memory");
    return Texture{a->handle, a->va, width, height, format};
}

void Device::readback(const Texture& t, std::vector<std::uint32_t>& pixels) {
    pixels.resize(std::size_t(t.width) * t.height);
    kmd_.cpuRead(t.handle, 0, pixels.data(), pixels.size() * 4);
}

std::unique_ptr<Context> Device::createContext(int priority) {
    return std::make_unique<Context>(kmd_, kmd_.createContext(priority));
}

// ================================== Context =================================

void Context::error(const std::string& msg) {
    errors_.push_back(msg);
    if (debugLayer_) std::fprintf(stderr, "[umd debug layer] %s\n", msg.c_str());
}

void Context::setSlot(Slot s, Op op, std::vector<std::uint32_t> payload) {
    slots_[s].op = op;
    slots_[s].want = std::move(payload);
    slots_[s].set = true;
}

// Emits the slot's packet only if the GPU does not already have that exact
// state in this command buffer. Applications re-set the same state all the
// time; filtering it here keeps command buffers small and the GPU busy with
// real work.
void Context::flushSlot(Slot s) {
    SlotState& st = slots_[s];
    if (!st.set) return;
    if (st.sentValid && st.sent == st.want) {
        ++stats_.redundantStateSkipped;
        return;
    }
    cmd_.begin(st.op);
    cmd_.append(st.want.data(), st.want.size());
    st.sent = st.want;
    st.sentValid = true;
    ++stats_.packets;
}

void Context::setPipeline(const PipelineDesc& d) {
    pipeline_ = d;
    setSlot(kPipeline, Op::SetPipeline,
            {static_cast<std::uint32_t>(d.cull), d.depthTest ? 1u : 0u, d.depthWrite ? 1u : 0u,
             static_cast<std::uint32_t>(d.shading)});
}

void Context::setVertexBuffer(const Buffer& b, std::uint32_t stride) {
    std::uint64_t va = b.va;
    setSlot(kVertexBuffer, Op::SetVertexBuffer,
            {static_cast<std::uint32_t>(va), static_cast<std::uint32_t>(va >> 32),
             static_cast<std::uint32_t>(b.size), stride});
}

void Context::setIndexBuffer(const Buffer& b) {
    std::uint64_t va = b.va;
    indexCount_ = static_cast<std::uint32_t>(b.size / 4);
    setSlot(kIndexBuffer, Op::SetIndexBuffer,
            {static_cast<std::uint32_t>(va), static_cast<std::uint32_t>(va >> 32), indexCount_});
}

void Context::setConstants(const Constants& c) {
    std::vector<std::uint32_t> w;
    w.reserve(36);
    for (int i = 0; i < 16; ++i) w.push_back(floatBits(c.mvp.m[i / 4][i % 4]));
    for (int i = 0; i < 16; ++i) w.push_back(floatBits(c.model.m[i / 4][i % 4]));
    w.push_back(floatBits(c.lightDir.x));
    w.push_back(floatBits(c.lightDir.y));
    w.push_back(floatBits(c.lightDir.z));
    w.push_back(floatBits(c.ambient));
    setSlot(kConstants, Op::SetConstants, std::move(w));
}

void Context::setRenderTargets(const Texture* color, const Texture* depth) {
    haveColor_ = color != nullptr;
    haveDepth_ = depth != nullptr;
    if (color) {
        if (color->format != Format::RGBA8) error("render target must be RGBA8");
        colorW_ = color->width;
        colorH_ = color->height;
        setSlot(kRenderTarget, Op::SetRenderTarget,
                {static_cast<std::uint32_t>(color->va), static_cast<std::uint32_t>(color->va >> 32),
                 color->width, color->height});
    } else {
        slots_[kRenderTarget].set = false;
    }
    if (depth) {
        if (depth->format != Format::D32Float) error("depth target must be D32Float");
        depthW_ = depth->width;
        depthH_ = depth->height;
        setSlot(kDepthTarget, Op::SetDepthTarget,
                {static_cast<std::uint32_t>(depth->va), static_cast<std::uint32_t>(depth->va >> 32),
                 depth->width, depth->height});
    } else {
        slots_[kDepthTarget].set = false;
    }
}

void Context::clearColor(float r, float g, float b, float a) {
    if (!haveColor_) {
        error("clearColor: no render target bound");
        return;
    }
    auto ch = [](float v) {
        v = v < 0 ? 0 : v > 1 ? 1 : v;
        return static_cast<std::uint32_t>(v * 255.0f + 0.5f);
    };
    flushSlot(kRenderTarget);
    flushSlot(kDepthTarget);
    cmd_.begin(Op::ClearColor);
    cmd_.u32(ch(r) | (ch(g) << 8) | (ch(b) << 16) | (ch(a) << 24));
    ++stats_.packets;
}

void Context::clearDepth(float depth) {
    if (!haveDepth_) {
        error("clearDepth: no depth target bound");
        return;
    }
    flushSlot(kRenderTarget);
    flushSlot(kDepthTarget);
    cmd_.begin(Op::ClearDepth);
    cmd_.f32(depth);
    ++stats_.packets;
}

// The checks a debug layer would make. A draw that fails them is dropped
// with a message instead of reaching the GPU and faulting there.
bool Context::validateDraw(std::uint32_t indexCount, std::uint32_t firstIndex) {
    const char* missing = !slots_[kPipeline].set        ? "pipeline"
                          : !slots_[kVertexBuffer].set  ? "vertex buffer"
                          : !slots_[kIndexBuffer].set   ? "index buffer"
                          : !slots_[kConstants].set     ? "constants"
                          : !haveColor_                 ? "render target"
                                                        : nullptr;
    if (missing) {
        error(std::string("drawIndexed: no ") + missing + " bound, draw dropped");
        return false;
    }
    if (pipeline_.depthTest && !haveDepth_) {
        error("drawIndexed: pipeline has depth test on but no depth target is bound, draw dropped");
        return false;
    }
    if (haveDepth_ && (depthW_ != colorW_ || depthH_ != colorH_)) {
        error("drawIndexed: depth target size does not match the render target, draw dropped");
        return false;
    }
    if (indexCount % 3 != 0) {
        error("drawIndexed: index count is not a multiple of 3, draw dropped");
        return false;
    }
    if (std::uint64_t(firstIndex) + indexCount > indexCount_) {
        error("drawIndexed: indices " + std::to_string(firstIndex) + ".." +
              std::to_string(firstIndex + indexCount) + " run past the index buffer (" +
              std::to_string(indexCount_) + " indices), draw dropped");
        return false;
    }
    return true;
}

void Context::drawIndexed(std::uint32_t indexCount, std::uint32_t firstIndex, std::int32_t baseVertex) {
    ++stats_.draws;
    if (!validateDraw(indexCount, firstIndex)) {
        ++stats_.drawsDropped;
        return;
    }
    for (int s = 0; s < kSlots; ++s) flushSlot(static_cast<Slot>(s));
    cmd_.begin(Op::DrawIndexed);
    cmd_.u32(indexCount);
    cmd_.u32(firstIndex);
    cmd_.i32(baseVertex);
    ++stats_.packets;
}

SubmitResult Context::flush() {
    SubmitResult r;
    if (cmd_.empty()) {
        r.fence = lastFence_;
        return r;
    }
    r = kmd_.submit(id_, cmd_.words());
    if (r.status == SubmitStatus::Ok) {
        lastFence_ = r.fence;
        stats_.wordsSubmitted += cmd_.words().size();
        ++stats_.submissions;
    } else {
        error(std::string("submit failed: ") + r.error);
    }
    lastWords_ = cmd_.words();
    cmd_.clear();
    // Each submission starts the GPU from reset state, so nothing counts as
    // already sent in the next command buffer.
    for (auto& s : slots_) s.sentValid = false;
    return r;
}

}  // namespace tgd
