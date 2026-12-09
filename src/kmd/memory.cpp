#include "memory.h"

#include <mutex>
#include <stdexcept>

namespace tgd {

// ----------------------------- BuddyAllocator -------------------------------

BuddyAllocator::BuddyAllocator(std::uint32_t totalPages) : totalPages_(totalPages) {
    if (totalPages == 0 || (totalPages & (totalPages - 1)) != 0)
        throw std::invalid_argument("buddy allocator needs a power-of-two page count");
    maxOrder_ = 0;
    while ((1u << maxOrder_) < totalPages) ++maxOrder_;
    freeLists_.resize(maxOrder_ + 1);
    freeLists_[maxOrder_].insert(0);
    freePages_ = totalPages;
}

std::int64_t BuddyAllocator::allocate(std::uint32_t order) {
    if (order > maxOrder_) return -1;

    // Find the smallest free block that is big enough.
    std::uint32_t k = order;
    while (k <= maxOrder_ && freeLists_[k].empty()) ++k;
    if (k > maxOrder_) return -1;

    std::uint32_t page = *freeLists_[k].begin();
    freeLists_[k].erase(freeLists_[k].begin());

    // Split it in halves until it has the requested size. The upper half of
    // each split goes back on the free list one order below.
    while (k > order) {
        --k;
        freeLists_[k].insert(page + (1u << k));
    }
    freePages_ -= 1u << order;
    return page;
}

void BuddyAllocator::free(std::uint32_t page, std::uint32_t order) {
    freePages_ += 1u << order;
    // The buddy of a block differs from it only in bit `order` of the page number.
    while (order < maxOrder_) {
        std::uint32_t buddy = page ^ (1u << order);
        auto it = freeLists_[order].find(buddy);
        if (it == freeLists_[order].end()) break;
        freeLists_[order].erase(it);
        page &= ~(1u << order);  // merged block starts at the lower of the two
        ++order;
    }
    freeLists_[order].insert(page);
}

std::uint32_t BuddyAllocator::largestFreeOrder() const {
    for (std::int64_t k = maxOrder_; k >= 0; --k)
        if (!freeLists_[k].empty()) return static_cast<std::uint32_t>(k);
    return static_cast<std::uint32_t>(-1);
}

// -------------------------------- PageTable ---------------------------------

namespace {
std::uint32_t dirIndex(GpuVA va) { return static_cast<std::uint32_t>((va >> 22) & 0x3FF); }
std::uint32_t leafIndex(GpuVA va) { return static_cast<std::uint32_t>((va >> 12) & 0x3FF); }
}  // namespace

void PageTable::map(GpuVA va, std::uint32_t pfn, bool writable) {
    if (va >> 32) throw std::out_of_range("GPU VA outside the 4 GiB address space");
    std::unique_lock lock(mutex_);
    auto& leaf = dir_[dirIndex(va)];
    if (!leaf) leaf = std::make_unique<Leaf>(Leaf{});
    (*leaf)[leafIndex(va)] = kPteValid | (writable ? kPteWritable : 0) | (pfn & kPtePfnMask);
}

void PageTable::unmap(GpuVA va) {
    std::unique_lock lock(mutex_);
    auto& leaf = dir_[dirIndex(va)];
    if (leaf) (*leaf)[leafIndex(va)] = 0;
    generation_.fetch_add(1, std::memory_order_release);
}

Pte PageTable::walk(GpuVA va) const {
    if (va >> 32) return 0;
    std::shared_lock lock(mutex_);
    const auto& leaf = dir_[dirIndex(va)];
    return leaf ? (*leaf)[leafIndex(va)] : 0;
}

}  // namespace tgd
