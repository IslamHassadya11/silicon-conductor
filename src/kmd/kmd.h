// The kernel-mode driver (KMD).
//
// It owns everything that must be trusted: GPU memory and its page table,
// the hardware ring the GPU reads work from, fences, scheduling between
// contexts, and validation of command buffers coming from user mode.
// The user-mode driver can only ask; the KMD decides.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "memory.h"

namespace tgd {

using AllocHandle = std::uint32_t;

// A point on one context's timeline. Each context executes its submissions in
// order, so "fence N of context C completed" means every earlier submission of
// C completed too. Different contexts can finish out of order because of
// priorities, which is why fences are per context.
struct Fence {
    std::uint32_t context = 0;
    std::uint64_t value = 0;
};

enum class SubmitStatus { Ok, Rejected, ContextLost };

struct SubmitResult {
    SubmitStatus status = SubmitStatus::Ok;
    Fence fence;
    std::string error;
};

// One entry of the hardware ring: where the GPU finds the commands.
struct Job {
    std::uint32_t context = 0;
    std::uint64_t fenceValue = 0;
    GpuVA commandsVA = 0;
    std::uint32_t commandWords = 0;
};

// What the GPU reports when it finishes a job (its "interrupt").
struct JobResult {
    bool faulted = false;
    std::string faultReason;
};

struct KmdStats {
    std::uint64_t submissions = 0;
    std::uint64_t rejected = 0;
    std::uint64_t jobsCompleted = 0;
    std::uint64_t gpuFaults = 0;
    std::uint64_t deferredFrees = 0;
    std::uint64_t bytesAllocated = 0;
};

class Kmd {
public:
    explicit Kmd(VideoMemory& vram, std::uint32_t ringCapacity = 4);

    // ---- memory ----------------------------------------------------------
    struct AllocInfo {
        AllocHandle handle = 0;
        GpuVA va = 0;
    };
    // Maps `bytes` of video memory into GPU address space, followed by one
    // unmapped guard page so that an overrun faults instead of silently
    // reading the next allocation.
    std::optional<AllocInfo> allocate(std::uint64_t bytes, bool gpuWritable);
    // The memory may still be in use by queued or running GPU work, so it is
    // released only once every context's last submitted fence has completed.
    void free(AllocHandle handle);
    // CPU access to an allocation, translated page by page through the page table.
    void cpuWrite(AllocHandle handle, std::uint64_t offset, const void* src, std::uint64_t size);
    void cpuRead(AllocHandle handle, std::uint64_t offset, void* dst, std::uint64_t size);

    // ---- contexts and submission ------------------------------------------
    // Higher priority contexts are scheduled first; equal priorities share the
    // GPU round-robin.
    std::uint32_t createContext(int priority);
    SubmitResult submit(std::uint32_t context, const std::vector<std::uint32_t>& words);
    void wait(Fence fence);
    bool isComplete(Fence fence);
    // True once a GPU fault has reset the context ("device lost").
    bool contextLost(std::uint32_t context, std::string* reason = nullptr);

    // ---- GPU side ----------------------------------------------------------
    // Blocks until the ring has work or shutdown() is called.
    bool acquireJob(Job& out);
    void completeJob(const Job& job, const JobResult& result);
    void shutdown();

    const PageTable& pageTable() const { return pageTable_; }
    VideoMemory& vram() { return vram_; }

    KmdStats stats();
    void setTrace(bool on) { trace_ = on; }
    std::uint32_t freePages();

private:
    struct Allocation {
        GpuVA va = 0;
        std::uint64_t size = 0;
        std::uint32_t pages = 0;
        bool writable = false;
        bool pendingFree = false;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> blocks;  // (first page, order)
    };
    struct Context {
        int priority = 0;
        std::deque<Job> queue;  // validated, waiting for room in the ring
        std::uint64_t lastSubmitted = 0;
        std::uint64_t completed = 0;
        bool lost = false;
        std::string lostReason;
    };
    struct DeferredFree {
        AllocHandle handle;
        std::vector<Fence> waitFor;
    };

    std::optional<AllocInfo> allocateLocked(std::uint64_t bytes, bool gpuWritable);
    void releaseLocked(AllocHandle handle);
    bool fenceDoneLocked(Fence f) const;
    void processDeferredLocked();
    void pumpLocked();  // the scheduler: moves jobs from context queues into the ring
    bool validateLocked(const std::vector<std::uint32_t>& words, std::string& error) const;
    bool rangeMappedLocked(GpuVA va, std::uint64_t size, bool needWritable, std::string& error) const;
    void copyLocked(AllocHandle h, std::uint64_t offset, void* buf, std::uint64_t size, bool toGpu);

    VideoMemory& vram_;
    BuddyAllocator buddy_;
    PageTable pageTable_;
    std::uint32_t ringCapacity_;

    std::mutex mutex_;
    std::condition_variable ringCv_;   // GPU waits for work
    std::condition_variable fenceCv_;  // CPU waits for fences
    bool shutdown_ = false;

    std::unordered_map<AllocHandle, Allocation> allocs_;
    std::map<GpuVA, AllocHandle> byVA_;
    AllocHandle nextHandle_ = 1;
    GpuVA nextVA_ = 0x10000000;  // the low 256 MiB stay unmapped to catch null-ish pointers

    std::vector<Context> contexts_;
    std::deque<Job> ring_;
    std::size_t rrCursor_ = 0;
    std::vector<DeferredFree> deferred_;
    std::unordered_map<std::uint64_t, AllocHandle> commandAllocs_;  // key: context << 40 | fence

    KmdStats stats_;
    bool trace_ = false;
};

}  // namespace tgd
