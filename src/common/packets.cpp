#include "packets.h"

#include <cstdio>

namespace tgd {

const char* opName(Op op) {
    switch (op) {
        case Op::Nop: return "NOP";
        case Op::SetPipeline: return "SET_PIPELINE";
        case Op::SetVertexBuffer: return "SET_VERTEX_BUFFER";
        case Op::SetIndexBuffer: return "SET_INDEX_BUFFER";
        case Op::SetConstants: return "SET_CONSTANTS";
        case Op::SetRenderTarget: return "SET_RENDER_TARGET";
        case Op::SetDepthTarget: return "SET_DEPTH_TARGET";
        case Op::ClearColor: return "CLEAR_COLOR";
        case Op::ClearDepth: return "CLEAR_DEPTH";
        case Op::DrawIndexed: return "DRAW_INDEXED";
        case Op::SignalFence: return "SIGNAL_FENCE";
        case Op::Count: break;
    }
    return "INVALID";
}

std::string describePacket(const std::uint32_t* p) {
    Op op = headerOp(p[0]);
    const std::uint32_t* a = p + 1;
    char buf[160];
    switch (op) {
        case Op::SetPipeline:
            std::snprintf(buf, sizeof buf, "cull=%s depthTest=%u depthWrite=%u shading=%s",
                          a[0] == 0 ? "none" : a[0] == 1 ? "back" : "front", a[1], a[2],
                          a[3] == 0 ? "unlit" : "lambert");
            break;
        case Op::SetVertexBuffer:
            std::snprintf(buf, sizeof buf, "va=0x%llx size=%u stride=%u",
                          static_cast<unsigned long long>(readVA(a)), a[2], a[3]);
            break;
        case Op::SetIndexBuffer:
            std::snprintf(buf, sizeof buf, "va=0x%llx count=%u",
                          static_cast<unsigned long long>(readVA(a)), a[2]);
            break;
        case Op::SetConstants:
            std::snprintf(buf, sizeof buf, "36 words (mvp, model, light=%.2f,%.2f,%.2f ambient=%.2f)",
                          bitsFloat(a[32]), bitsFloat(a[33]), bitsFloat(a[34]), bitsFloat(a[35]));
            break;
        case Op::SetRenderTarget:
        case Op::SetDepthTarget:
            std::snprintf(buf, sizeof buf, "va=0x%llx %ux%u",
                          static_cast<unsigned long long>(readVA(a)), a[2], a[3]);
            break;
        case Op::ClearColor:
            std::snprintf(buf, sizeof buf, "rgba=#%08x", a[0]);
            break;
        case Op::ClearDepth:
            std::snprintf(buf, sizeof buf, "depth=%.3f", bitsFloat(a[0]));
            break;
        case Op::DrawIndexed:
            std::snprintf(buf, sizeof buf, "count=%u first=%u baseVertex=%d", a[0], a[1],
                          static_cast<std::int32_t>(a[2]));
            break;
        case Op::SignalFence:
            std::snprintf(buf, sizeof buf, "context=%u value=%llu", a[0],
                          static_cast<unsigned long long>(readVA(a + 1)));
            break;
        default:
            buf[0] = '\0';
    }
    return std::string(opName(op)) + " " + buf;
}

}  // namespace tgd
