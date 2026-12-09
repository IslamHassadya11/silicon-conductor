// GPU memory management owned by the kernel-mode driver:
//   * a buddy allocator for physical pages of video memory, and
//   * a two-level GPU page table that maps GPU virtual addresses to those pages.
//
// The GPU never sees physical addresses directly. Everything it reads or
// writes goes through its MMU, which walks the page table below, so the kernel
// driver decides exactly what each piece of work is allowed to touch.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <set>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

#include "../common/packets.h"

namespace tgd {

constexpr std::uint32_t kPageSize = 4096;
constexpr std::uint32_t kPageShift = 12;

// ---------------------------------------------------------------------------
// Buddy allocator over physical page frames.
//
// Blocks are 2^order pages. Freeing a block merges it with its "buddy" (the
// neighbouring block of the same size) whenever that buddy is free too, which
// keeps external fragmentation low without any compaction.
// ---------------------------------------------------------------------------
class BuddyAllocator {
public:
    explicit BuddyAllocator(std::uint32_t totalPages);

    // Returns the first page of a 2^order block, or -1 when no block is left.
    std::int64_t allocate(std::uint32_t order);
    void free(std::uint32_t page, std::uint32_t order);

    std::uint32_t freePages() const { return freePages_; }
    std::uint32_t largestFreeOrder() const;  // -1 cast to uint when empty
    std::uint32_t maxOrder() const { return maxOrder_; }

private:
    std::uint32_t totalPages_;
    std::uint32_t maxOrder_;
    std::uint32_t freePages_ = 0;
    std::vector<std::set<std::uint32_t>> freeLists_;  // one per order
};

// ---------------------------------------------------------------------------
// Page table entry: bit 31 = valid, bit 30 = GPU-writable, bits 0..23 = page
// frame number.
// ---------------------------------------------------------------------------
using Pte = std::uint32_t;
constexpr Pte kPteValid = 1u << 31;
constexpr Pte kPteWritable = 1u << 30;
constexpr Pte kPtePfnMask = 0x00FFFFFF;

// Two-level table: 1024 directory entries x 1024 entries x 4 KiB = 4 GiB of
// GPU virtual address space. Second-level tables are created on demand, so
// unused address space costs nothing.
class PageTable {
public:
    void map(GpuVA va, std::uint32_t pfn, bool writable);
    void unmap(GpuVA va);
    // Walks the table. Returns 0 for an unmapped address.
    Pte walk(GpuVA va) const;

    // Bumped on every unmap. GPU TLBs compare it to their own copy and flush
    // when it changes: a simple form of TLB shootdown.
    std::uint64_t generation() const { return generation_.load(std::memory_order_acquire); }

private:
    using Leaf = std::array<Pte, 1024>;
    mutable std::shared_mutex mutex_;  // GPU walks take it shared, the driver exclusive
    std::array<std::unique_ptr<Leaf>, 1024> dir_{};
    std::atomic<std::uint64_t> generation_{0};
};

// Physical video memory: a plain byte array indexed by physical address.
class VideoMemory {
public:
    explicit VideoMemory(std::size_t bytes) : bytes_(bytes) {}
    std::uint8_t* at(std::uint64_t pa) { return bytes_.data() + pa; }
    std::size_t size() const { return bytes_.size(); }
    std::uint32_t pages() const { return static_cast<std::uint32_t>(bytes_.size() / kPageSize); }

private:
    std::vector<std::uint8_t> bytes_;
};

}  // namespace tgd
