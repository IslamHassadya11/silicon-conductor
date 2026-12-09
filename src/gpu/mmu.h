// The GPU's memory management unit, with a small fully associative TLB.
//
// Every GPU memory access goes through translate(). A hit in the TLB costs a
// few compares; a miss walks the kernel driver's page table. An access to an
// unmapped page, or a write to a read-only page, is a page fault: the access
// fails and the reason is kept so the job can be aborted and reported.
#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "../kmd/memory.h"

namespace tgd {

class Mmu {
public:
    Mmu(const PageTable& table, VideoMemory& vram) : table_(table), vram_(vram) {
        generation_ = table_.generation();
    }

    // Returns a pointer into video memory, or nullptr on a page fault.
    std::uint8_t* translate(GpuVA va, bool write) {
        std::uint64_t vpn = va >> kPageShift;
        Pte pte = 0;
        bool hit = false;
        for (auto& e : tlb_) {
            if (e.valid && e.vpn == vpn) {
                pte = e.pte;
                hit = true;
                break;
            }
        }
        if (hit) {
            ++hits_;
        } else {
            ++misses_;
            pte = table_.walk(va);
            if (pte & kPteValid) {
                tlb_[next_] = {vpn, pte, true};  // FIFO replacement
                next_ = (next_ + 1) % tlb_.size();
            }
        }
        if (!(pte & kPteValid)) return fault(va, write, "unmapped page");
        if (write && !(pte & kPteWritable)) return fault(va, write, "write to read-only page");
        std::uint64_t pa = (static_cast<std::uint64_t>(pte & kPtePfnMask) << kPageShift) |
                           (va & (kPageSize - 1));
        return vram_.at(pa);
    }

    bool read32(GpuVA va, std::uint32_t& out) {
        std::uint8_t* p = translate(va, false);
        if (!p) return false;
        std::memcpy(&out, p, 4);
        return true;
    }
    bool write32(GpuVA va, std::uint32_t v) {
        std::uint8_t* p = translate(va, true);
        if (!p) return false;
        std::memcpy(p, &v, 4);
        return true;
    }

    // Called at the start of each job: if the driver unmapped anything since
    // this TLB was filled, its cached translations may be stale.
    void syncWithPageTable() {
        std::uint64_t g = table_.generation();
        if (g != generation_) {
            for (auto& e : tlb_) e.valid = false;
            generation_ = g;
        }
    }

    const std::string& faultReason() const { return fault_; }
    bool faulted() const { return !fault_.empty(); }
    std::uint64_t hits() const { return hits_; }
    std::uint64_t misses() const { return misses_; }

private:
    std::uint8_t* fault(GpuVA va, bool write, const char* why) {
        if (fault_.empty()) {
            char buf[128];
            std::snprintf(buf, sizeof buf, "page fault on %s at VA 0x%llx (%s)", write ? "write" : "read",
                          static_cast<unsigned long long>(va), why);
            fault_ = buf;
        }
        return nullptr;
    }

    struct Entry {
        std::uint64_t vpn = 0;
        Pte pte = 0;
        bool valid = false;
    };
    const PageTable& table_;
    VideoMemory& vram_;
    std::array<Entry, 16> tlb_{};
    std::size_t next_ = 0;
    std::uint64_t generation_ = 0;
    std::uint64_t hits_ = 0, misses_ = 0;
    std::string fault_;
};

}  // namespace tgd
