#include "kmd.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace tgd {

namespace {
std::uint64_t commandKey(std::uint32_t ctx, std::uint64_t fence) {
    return (static_cast<std::uint64_t>(ctx) << 40) | fence;
}
}  // namespace

Kmd::Kmd(VideoMemory& vram, std::uint32_t ringCapacity)
    : vram_(vram), buddy_(vram.pages()), ringCapacity_(ringCapacity) {}

// ================================ memory ====================================

std::optional<Kmd::AllocInfo> Kmd::allocate(std::uint64_t bytes, bool gpuWritable) {
    std::lock_guard lock(mutex_);
    return allocateLocked(bytes, gpuWritable);
}

std::optional<Kmd::AllocInfo> Kmd::allocateLocked(std::uint64_t bytes, bool gpuWritable) {
    if (bytes == 0) return std::nullopt;
    std::uint32_t pages = static_cast<std::uint32_t>((bytes + kPageSize - 1) / kPageSize);

    // Split the request into power-of-two blocks, largest first (300 pages ->
    // 256 + 32 + 8 + 4). Nothing is wasted to rounding, and the blocks need not
    // be next to each other in physical memory: the page table hides that.
    Allocation a;
    a.size = bytes;
    a.pages = pages;
    a.writable = gpuWritable;
    std::uint32_t remaining = pages;
    while (remaining > 0) {
        std::uint32_t order = 0;
        while (order < buddy_.maxOrder() && (2u << order) <= remaining) ++order;
        std::int64_t first = buddy_.allocate(order);
        // No block that size: try smaller ones before giving up.
        while (first < 0 && order > 0) first = buddy_.allocate(--order);
        if (first < 0) {
            for (auto [p, o] : a.blocks) buddy_.free(p, o);
            return std::nullopt;  // out of video memory
        }
        a.blocks.emplace_back(static_cast<std::uint32_t>(first), order);
        remaining -= 1u << order;
    }

    a.va = nextVA_;
    GpuVA va = a.va;
    for (auto [first, order] : a.blocks)
        for (std::uint32_t i = 0; i < (1u << order); ++i, va += kPageSize)
            pageTable_.map(va, first + i, gpuWritable);
    nextVA_ = va + kPageSize;  // leave one unmapped guard page

    AllocHandle h = nextHandle_++;
    byVA_[a.va] = h;
    allocs_[h] = std::move(a);
    stats_.bytesAllocated += bytes;
    return AllocInfo{h, allocs_[h].va};
}

void Kmd::free(AllocHandle handle) {
    std::lock_guard lock(mutex_);
    auto it = allocs_.find(handle);
    if (it == allocs_.end() || it->second.pendingFree) return;
    it->second.pendingFree = true;  // new submissions may no longer reference it

    DeferredFree d{handle, {}};
    for (std::uint32_t c = 0; c < contexts_.size(); ++c)
        if (contexts_[c].lastSubmitted > contexts_[c].completed)
            d.waitFor.push_back({c, contexts_[c].lastSubmitted});
    if (d.waitFor.empty()) {
        releaseLocked(handle);
    } else {
        ++stats_.deferredFrees;
        if (trace_)
            std::fprintf(stderr, "[kmd] free of allocation %u deferred until %zu fence(s) complete\n",
                         handle, d.waitFor.size());
        deferred_.push_back(std::move(d));
    }
}

void Kmd::releaseLocked(AllocHandle handle) {
    auto it = allocs_.find(handle);
    if (it == allocs_.end()) return;
    Allocation& a = it->second;
    for (std::uint32_t i = 0; i < a.pages; ++i) pageTable_.unmap(a.va + GpuVA(i) * kPageSize);
    for (auto [p, o] : a.blocks) buddy_.free(p, o);
    stats_.bytesAllocated -= a.size;
    byVA_.erase(a.va);
    allocs_.erase(it);
}

void Kmd::cpuWrite(AllocHandle h, std::uint64_t offset, const void* src, std::uint64_t size) {
    std::lock_guard lock(mutex_);
    copyLocked(h, offset, const_cast<void*>(src), size, true);
}

void Kmd::cpuRead(AllocHandle h, std::uint64_t offset, void* dst, std::uint64_t size) {
    std::lock_guard lock(mutex_);
    copyLocked(h, offset, dst, size, false);
}

void Kmd::copyLocked(AllocHandle h, std::uint64_t offset, void* buf, std::uint64_t size, bool toGpu) {
    auto it = allocs_.find(h);
    if (it == allocs_.end() || offset + size > it->second.size)
        throw std::out_of_range("CPU access outside the allocation");
    auto* bytes = static_cast<std::uint8_t*>(buf);
    GpuVA va = it->second.va + offset;
    while (size > 0) {
        // Copy up to the end of the current page, then translate the next one.
        std::uint64_t inPage = va & (kPageSize - 1);
        std::uint64_t n = std::min<std::uint64_t>(size, kPageSize - inPage);
        Pte pte = pageTable_.walk(va);
        std::uint64_t pa = (static_cast<std::uint64_t>(pte & kPtePfnMask) << kPageShift) | inPage;
        if (toGpu) std::memcpy(vram_.at(pa), bytes, n);
        else std::memcpy(bytes, vram_.at(pa), n);
        bytes += n;
        va += n;
        size -= n;
    }
}

std::uint32_t Kmd::freePages() {
    std::lock_guard lock(mutex_);
    return buddy_.freePages();
}

// =========================== contexts and fences ============================

std::uint32_t Kmd::createContext(int priority) {
    std::lock_guard lock(mutex_);
    contexts_.push_back(Context{});
    contexts_.back().priority = priority;
    return static_cast<std::uint32_t>(contexts_.size() - 1);
}

bool Kmd::fenceDoneLocked(Fence f) const {
    return f.context < contexts_.size() && contexts_[f.context].completed >= f.value;
}

bool Kmd::isComplete(Fence f) {
    std::lock_guard lock(mutex_);
    return fenceDoneLocked(f);
}

void Kmd::wait(Fence f) {
    std::unique_lock lock(mutex_);
    fenceCv_.wait(lock, [&] { return fenceDoneLocked(f) || shutdown_; });
}

bool Kmd::contextLost(std::uint32_t ctx, std::string* reason) {
    std::lock_guard lock(mutex_);
    if (ctx >= contexts_.size()) return true;
    if (reason) *reason = contexts_[ctx].lostReason;
    return contexts_[ctx].lost;
}

// ================================ validation ================================

bool Kmd::rangeMappedLocked(GpuVA va, std::uint64_t size, bool needWritable, std::string& error) const {
    // The allocation with the highest start address not above `va`.
    auto it = byVA_.upper_bound(va);
    if (it == byVA_.begin()) {
        error = "address is not inside any allocation";
        return false;
    }
    --it;
    const Allocation& a = allocs_.at(it->second);
    if (va >= a.va + a.size) {
        error = "address is not inside any allocation";
        return false;
    }
    if (va + size > a.va + a.size) {
        error = "range runs past the end of its allocation";
        return false;
    }
    if (a.pendingFree) {
        error = "allocation was already freed (use after free)";
        return false;
    }
    if (needWritable && !a.writable) {
        error = "render target allocation is not GPU-writable";
        return false;
    }
    return true;
}

// Checks a command buffer before any of it reaches the GPU. User mode is not
// trusted: a bad packet length could make the GPU decode garbage, and a bad
// address could let one process make the GPU touch memory it does not own.
bool Kmd::validateLocked(const std::vector<std::uint32_t>& w, std::string& error) const {
    std::size_t i = 0;
    while (i < w.size()) {
        Op op = headerOp(w[i]);
        if (static_cast<std::uint16_t>(op) >= static_cast<std::uint16_t>(Op::Count)) {
            error = "unknown opcode at word " + std::to_string(i);
            return false;
        }
        std::uint16_t n = headerWords(w[i]);
        if (n != kPayloadWords[static_cast<int>(op)] || i + 1 + n > w.size()) {
            error = std::string("bad payload length for ") + opName(op) + " at word " + std::to_string(i);
            return false;
        }
        const std::uint32_t* a = &w[i + 1];
        std::string why;
        switch (op) {
            case Op::SignalFence:
                error = "SIGNAL_FENCE is reserved for the kernel driver";
                return false;
            case Op::SetVertexBuffer:
                if (a[3] == 0 || !rangeMappedLocked(readVA(a), a[2], false, why)) {
                    error = "SET_VERTEX_BUFFER: " + (a[3] == 0 ? std::string("zero stride") : why);
                    return false;
                }
                break;
            case Op::SetIndexBuffer:
                if (!rangeMappedLocked(readVA(a), std::uint64_t(a[2]) * 4, false, why)) {
                    error = "SET_INDEX_BUFFER: " + why;
                    return false;
                }
                break;
            case Op::SetRenderTarget:
            case Op::SetDepthTarget:
                if (a[2] == 0 || a[3] == 0 || a[2] > 4096 || a[3] > 4096 ||
                    !rangeMappedLocked(readVA(a), std::uint64_t(a[2]) * a[3] * 4, true, why)) {
                    error = std::string(opName(op)) + ": " + (why.empty() ? "bad size" : why);
                    return false;
                }
                break;
            default:
                break;
        }
        i += 1 + n;
    }
    return true;
}

// ================================ submission ================================

SubmitResult Kmd::submit(std::uint32_t ctx, const std::vector<std::uint32_t>& words) {
    std::lock_guard lock(mutex_);
    SubmitResult r;
    ++stats_.submissions;
    if (ctx >= contexts_.size()) {
        r.status = SubmitStatus::Rejected;
        r.error = "no such context";
        return r;
    }
    Context& c = contexts_[ctx];
    if (c.lost) {
        r.status = SubmitStatus::ContextLost;
        r.error = c.lostReason;
        return r;
    }
    if (!validateLocked(words, r.error)) {
        ++stats_.rejected;
        r.status = SubmitStatus::Rejected;
        if (trace_) std::fprintf(stderr, "[kmd] rejected submission from context %u: %s\n", ctx, r.error.c_str());
        return r;
    }

    // Validate first, then copy into memory the user cannot touch. Validating
    // user memory in place would let user mode change it after the check.
    std::uint64_t fenceValue = ++c.lastSubmitted;
    std::vector<std::uint32_t> stream = words;
    stream.push_back(makeHeader(Op::SignalFence));
    stream.push_back(ctx);
    stream.push_back(static_cast<std::uint32_t>(fenceValue));
    stream.push_back(static_cast<std::uint32_t>(fenceValue >> 32));

    auto mem = allocateLocked(stream.size() * 4, /*gpuWritable=*/false);
    if (!mem) {
        --c.lastSubmitted;
        r.status = SubmitStatus::Rejected;
        r.error = "out of video memory for the command buffer";
        return r;
    }
    copyLocked(mem->handle, 0, stream.data(), stream.size() * 4, true);
    commandAllocs_[commandKey(ctx, fenceValue)] = mem->handle;

    c.queue.push_back(Job{ctx, fenceValue, mem->va, static_cast<std::uint32_t>(stream.size())});
    if (trace_)
        std::fprintf(stderr, "[kmd] context %u submitted %zu words -> fence %llu\n", ctx, words.size(),
                     static_cast<unsigned long long>(fenceValue));
    pumpLocked();
    r.fence = {ctx, fenceValue};
    return r;
}

void Kmd::pumpLocked() {
    while (ring_.size() < ringCapacity_) {
        // Highest priority wins; among equals, continue round-robin after the
        // context served last so nobody starves.
        int best = -1;
        int bestPriority = 0;
        for (std::size_t k = 0; k < contexts_.size(); ++k) {
            std::size_t c = (rrCursor_ + 1 + k) % contexts_.size();
            if (contexts_[c].queue.empty()) continue;
            if (best < 0 || contexts_[c].priority > bestPriority) {
                best = static_cast<int>(c);
                bestPriority = contexts_[c].priority;
            }
        }
        if (best < 0) return;
        rrCursor_ = static_cast<std::size_t>(best);
        ring_.push_back(contexts_[best].queue.front());
        contexts_[best].queue.pop_front();
        ringCv_.notify_one();
    }
}

bool Kmd::acquireJob(Job& out) {
    std::unique_lock lock(mutex_);
    ringCv_.wait(lock, [&] { return !ring_.empty() || shutdown_; });
    if (shutdown_) return false;
    out = ring_.front();  // stays in the ring until it completes
    return true;
}

void Kmd::completeJob(const Job& job, const JobResult& result) {
    std::lock_guard lock(mutex_);
    if (!ring_.empty()) ring_.pop_front();
    Context& c = contexts_[job.context];
    c.completed = std::max(c.completed, job.fenceValue);
    ++stats_.jobsCompleted;

    if (result.faulted && !c.lost) {
        // Reset the context, like a GPU hang/fault recovery: everything it had
        // queued is dropped and its fences are signalled so nobody waits forever.
        ++stats_.gpuFaults;
        c.lost = true;
        c.lostReason = result.faultReason;
        for (const Job& j : c.queue) {
            c.completed = std::max(c.completed, j.fenceValue);
            auto it = commandAllocs_.find(commandKey(j.context, j.fenceValue));
            if (it != commandAllocs_.end()) {
                releaseLocked(it->second);
                commandAllocs_.erase(it);
            }
        }
        c.queue.clear();
        std::fprintf(stderr, "[kmd] GPU fault in context %u: %s. Context reset.\n", job.context,
                     result.faultReason.c_str());
    }
    if (trace_)
        std::fprintf(stderr, "[kmd] fence %llu of context %u signalled\n",
                     static_cast<unsigned long long>(job.fenceValue), job.context);

    auto it = commandAllocs_.find(commandKey(job.context, job.fenceValue));
    if (it != commandAllocs_.end()) {
        releaseLocked(it->second);
        commandAllocs_.erase(it);
    }
    processDeferredLocked();
    pumpLocked();
    fenceCv_.notify_all();
}

void Kmd::processDeferredLocked() {
    auto done = [&](const DeferredFree& d) {
        for (const Fence& f : d.waitFor)
            if (!fenceDoneLocked(f)) return false;
        return true;
    };
    for (auto it = deferred_.begin(); it != deferred_.end();) {
        if (done(*it)) {
            if (trace_) std::fprintf(stderr, "[kmd] deferred free of allocation %u released\n", it->handle);
            releaseLocked(it->handle);
            it = deferred_.erase(it);
        } else {
            ++it;
        }
    }
}

void Kmd::shutdown() {
    std::lock_guard lock(mutex_);
    shutdown_ = true;
    ringCv_.notify_all();
    fenceCv_.notify_all();
}

KmdStats Kmd::stats() {
    std::lock_guard lock(mutex_);
    return stats_;
}

}  // namespace tgd
