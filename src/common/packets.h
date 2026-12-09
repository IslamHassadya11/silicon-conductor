// The command format shared by every layer of the stack.
//
// The user-mode driver encodes API calls into a command buffer made of 32-bit
// words. Every packet starts with one header word: the opcode in the low 16 bits
// and the payload length in words in the high 16 bits. The kernel-mode driver
// validates the stream before the GPU sees it, and the simulated GPU's command
// processor decodes it from GPU memory.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace tgd {

using GpuVA = std::uint64_t;

enum class Op : std::uint16_t {
    Nop = 0,
    SetPipeline,      // cull mode, depth test, depth write, shading model
    SetVertexBuffer,  // va, size in bytes, stride
    SetIndexBuffer,   // va, index count (32-bit indices)
    SetConstants,     // MVP matrix, model matrix, light direction + ambient
    SetRenderTarget,  // va, width, height (RGBA8)
    SetDepthTarget,   // va, width, height (32-bit float)
    ClearColor,       // packed RGBA8
    ClearDepth,       // float
    DrawIndexed,      // index count, first index, base vertex
    SignalFence,      // context id, fence value. Only the kernel driver may emit it.
    Count
};

enum class CullMode : std::uint32_t { None = 0, Back = 1, Front = 2 };
enum class Shading : std::uint32_t { Unlit = 0, Lambert = 1 };

// Payload length in 32-bit words for each opcode. The kernel driver rejects
// packets whose header disagrees with this table.
constexpr std::uint16_t kPayloadWords[] = {
    0,   // Nop
    4,   // SetPipeline
    4,   // SetVertexBuffer
    3,   // SetIndexBuffer
    36,  // SetConstants
    4,   // SetRenderTarget
    4,   // SetDepthTarget
    1,   // ClearColor
    1,   // ClearDepth
    3,   // DrawIndexed
    3,   // SignalFence
};
static_assert(sizeof(kPayloadWords) / sizeof(kPayloadWords[0]) ==
              static_cast<std::size_t>(Op::Count));

// Fixed vertex layout: position, normal, color (9 floats).
constexpr std::uint32_t kVertexFloats = 9;
constexpr std::uint32_t kVertexStride = kVertexFloats * sizeof(float);

inline std::uint32_t makeHeader(Op op) {
    return static_cast<std::uint32_t>(op) |
           (static_cast<std::uint32_t>(kPayloadWords[static_cast<int>(op)]) << 16);
}
inline Op headerOp(std::uint32_t h) { return static_cast<Op>(h & 0xFFFF); }
inline std::uint16_t headerWords(std::uint32_t h) { return static_cast<std::uint16_t>(h >> 16); }

inline std::uint32_t floatBits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return u;
}
inline float bitsFloat(std::uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}
inline GpuVA readVA(const std::uint32_t* p) {
    return static_cast<GpuVA>(p[0]) | (static_cast<GpuVA>(p[1]) << 32);
}

// A growable stream of command words.
class CommandBuffer {
public:
    void begin(Op op) { words_.push_back(makeHeader(op)); }
    void u32(std::uint32_t v) { words_.push_back(v); }
    void i32(std::int32_t v) { words_.push_back(static_cast<std::uint32_t>(v)); }
    void f32(float v) { words_.push_back(floatBits(v)); }
    void va(GpuVA v) {
        words_.push_back(static_cast<std::uint32_t>(v));
        words_.push_back(static_cast<std::uint32_t>(v >> 32));
    }
    void append(const std::uint32_t* w, std::size_t n) { words_.insert(words_.end(), w, w + n); }

    const std::vector<std::uint32_t>& words() const { return words_; }
    std::vector<std::uint32_t>& words() { return words_; }
    bool empty() const { return words_.empty(); }
    void clear() { words_.clear(); }

private:
    std::vector<std::uint32_t> words_;
};

const char* opName(Op op);

// One human-readable line for the packet starting at `p` (header + payload).
// Used by the trace output and the cmddump tool.
std::string describePacket(const std::uint32_t* p);

}  // namespace tgd
