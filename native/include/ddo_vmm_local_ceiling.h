#pragma once
// WDDM local-budget ceiling (Windows, cold opt-in).
//
// With the default NVIDIA "CUDA - Sysmem Fallback Policy", a WDDM device
// allocation above the process's local video-memory budget does not fail: the
// video memory manager places or demotes device pages in system memory and
// pages them back on use. Native pool recovery then never sees a capacity
// refusal. The ceiling compares the DXGI local budget and usage before new
// device backing is created and refuses an over-budget creation like a Driver
// capacity refusal, so the pool releases its own backing first. It is soft:
// when nothing can be released, the request is handed to the Driver unchanged.
// Pinned host memory (the non-local segment, e.g. the source cache) is never
// checked against it.
#include <cstdint>
#include <cstddef>
#include <mutex>

namespace ddo_vmm_detail {

// Pure admission rule. A zero budget is an unavailable observation and never
// refuses. The reserve is kept free below the budget.
constexpr bool local_ceiling_admits(uint64_t budget, uint64_t usage, uint64_t required,
                                    uint64_t reserve) noexcept {
    if (!budget) return true;
    if (reserve >= budget) return false;
    const uint64_t limit = budget - reserve;
    return usage <= limit && required <= limit - usage;
}

enum class LocalCeilingDecision { admit, refuse, unobserved };

// One DXGI observation per window. Bytes admitted since the observation are
// added to its usage, so a burst of unit creations is not admitted against a
// stale usage. A refusal invalidates the observation so the next decision
// (after a release) queries again. Releases since the observation are not
// subtracted; the window bounds that conservative error.
class LocalCeilingObservation {
public:
    // query(budget, usage) -> bool; called with this object's lock held only.
    template <class Query>
    LocalCeilingDecision decide(uint64_t now_ns, uint64_t max_age_ns, uint64_t required,
                                uint64_t reserve, Query&& query) {
        std::scoped_lock lock(mutex_);
        if (!valid_ || now_ns < observed_ns_ || now_ns - observed_ns_ > max_age_ns) {
            uint64_t budget = 0, usage = 0;
            if (!query(budget, usage)) { valid_ = false; return LocalCeilingDecision::unobserved; }
            budget_ = budget; usage_ = usage; admitted_ = 0; observed_ns_ = now_ns; valid_ = true;
        }
        const uint64_t projected = usage_ > UINT64_MAX - admitted_ ? UINT64_MAX : usage_ + admitted_;
        if (!local_ceiling_admits(budget_, projected, required, reserve)) {
            valid_ = false;
            return LocalCeilingDecision::refuse;
        }
        admitted_ = required > UINT64_MAX - admitted_ ? UINT64_MAX : admitted_ + required;
        return LocalCeilingDecision::admit;
    }
    void invalidate() {
        std::scoped_lock lock(mutex_);
        valid_ = false;
    }

private:
    std::mutex mutex_;
    bool valid_ = false;
    uint64_t budget_ = 0, usage_ = 0, admitted_ = 0, observed_ns_ = 0;
};

// Defined by the span pool (ddo_vmm_torch_pool.cpp). False when the ceiling is
// disabled, unsupported by the build, bypassed by the current request, or the
// budget is unobservable.
// Pool unit creation: true refuses the creation as a capacity refusal.
bool local_ceiling_refuses(int device, size_t bytes) noexcept;
// Model-arena page creation: true asks the arena to release completed idle
// pool backing first. The page is then created regardless.
bool local_ceiling_arena_over_budget(int device, size_t bytes) noexcept;

}  // namespace ddo_vmm_detail
