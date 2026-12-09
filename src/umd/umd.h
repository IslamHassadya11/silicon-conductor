// The user-mode driver (UMD) and the small Direct3D-style API it implements.
//
// Applications create buffers, textures and pipelines on a Device and record
// work on a Context. The UMD validates every draw the way a debug layer would,
// tracks state so that only changes reach the GPU, encodes packets into a
// command buffer, and hands finished buffers to the kernel driver.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../common/math.h"
#include "../common/packets.h"
#include "../kmd/kmd.h"

namespace tgd {

struct Vertex {
    Vec3 position;
    Vec3 normal;
    Vec3 color;
};
static_assert(sizeof(Vertex) == kVertexStride);

struct Buffer {
    AllocHandle handle = 0;
    GpuVA va = 0;
    std::uint64_t size = 0;
};

enum class Format { RGBA8, D32Float };

struct Texture {
    AllocHandle handle = 0;
    GpuVA va = 0;
    std::uint32_t width = 0, height = 0;
    Format format = Format::RGBA8;
};

struct PipelineDesc {
    CullMode cull = CullMode::Back;
    bool depthTest = true;
    bool depthWrite = true;
    Shading shading = Shading::Lambert;
};

struct Constants {
    Mat4 mvp = Mat4::identity();
    Mat4 model = Mat4::identity();
    Vec3 lightDir{0, -1, 0};
    float ambient = 0.2f;
};

struct UmdStats {
    std::uint64_t draws = 0;
    std::uint64_t drawsDropped = 0;  // rejected by validation
    std::uint64_t packets = 0;
    std::uint64_t redundantStateSkipped = 0;
    std::uint64_t wordsSubmitted = 0;
    std::uint64_t submissions = 0;
};

class Context;

class Device {
public:
    explicit Device(Kmd& kmd) : kmd_(kmd) {}

    // Read-only to the GPU: vertex and index data.
    Buffer createBuffer(std::uint64_t size, const void* data);
    Texture createTexture(std::uint32_t width, std::uint32_t height, Format format);
    void destroy(const Buffer& b) { kmd_.free(b.handle); }
    void destroy(const Texture& t) { kmd_.free(t.handle); }
    void readback(const Texture& t, std::vector<std::uint32_t>& pixels);

    std::unique_ptr<Context> createContext(int priority = 0);
    Kmd& kmd() { return kmd_; }

private:
    Kmd& kmd_;
};

class Context {
public:
    Context(Kmd& kmd, std::uint32_t id) : kmd_(kmd), id_(id) {}

    void setPipeline(const PipelineDesc& desc);
    void setVertexBuffer(const Buffer& b, std::uint32_t stride = kVertexStride);
    void setIndexBuffer(const Buffer& b);
    void setConstants(const Constants& c);
    void setRenderTargets(const Texture* color, const Texture* depth);

    void clearColor(float r, float g, float b, float a = 1.0f);
    void clearDepth(float depth = 1.0f);
    void drawIndexed(std::uint32_t indexCount, std::uint32_t firstIndex = 0, std::int32_t baseVertex = 0);

    // Sends the recorded commands to the kernel driver.
    SubmitResult flush();
    void wait(Fence f) { kmd_.wait(f); }
    Fence lastFence() const { return lastFence_; }

    void setDebugLayer(bool on) { debugLayer_ = on; }
    const std::vector<std::string>& errors() const { return errors_; }
    const UmdStats& stats() const { return stats_; }
    const std::vector<std::uint32_t>& lastSubmittedWords() const { return lastWords_; }
    std::uint32_t id() const { return id_; }

private:
    // Each piece of GPU state lives in a slot. `want` is what the application
    // asked for; `sent` is what the current command buffer already told the GPU.
    enum Slot { kPipeline, kVertexBuffer, kIndexBuffer, kConstants, kRenderTarget, kDepthTarget, kSlots };
    struct SlotState {
        Op op = Op::Nop;
        std::vector<std::uint32_t> want;
        std::vector<std::uint32_t> sent;
        bool set = false;
        bool sentValid = false;
    };

    void setSlot(Slot s, Op op, std::vector<std::uint32_t> payload);
    void flushSlot(Slot s);
    bool validateDraw(std::uint32_t indexCount, std::uint32_t firstIndex);
    void error(const std::string& msg);

    Kmd& kmd_;
    std::uint32_t id_;
    std::array<SlotState, kSlots> slots_{};
    PipelineDesc pipeline_;
    std::uint32_t indexCount_ = 0;
    std::uint32_t colorW_ = 0, colorH_ = 0, depthW_ = 0, depthH_ = 0;
    bool haveColor_ = false, haveDepth_ = false;

    CommandBuffer cmd_;
    Fence lastFence_;
    std::vector<std::uint32_t> lastWords_;
    std::vector<std::string> errors_;
    bool debugLayer_ = true;
    UmdStats stats_;
};

}  // namespace tgd
