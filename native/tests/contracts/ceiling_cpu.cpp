// WDDM local-budget ceiling: actual pool, CPU Driver and DXGI doubles only.
#include "auto_cpu.cpp"

// Export field indexes (ddo_exp_segmented_last_refusal order).
enum Field : size_t {
    f_available, f_request, f_deficit, f_owner_new, f_operation, f_first, f_barrier, f_continuation,
    f_rb_fresh, f_rb_released, f_rb_retained, f_t1_pool_busy, f_t1_owners, f_t1_owners_busy,
    f_t1_scanned, f_t1_released, f_t1_pending, f_t1_live, f_t1_quarantined, f_t1_discarded,
    f_t1_excluded, f_t2_evictable, f_t2_busy, f_t2_evictions, f_t2_bytes, f_t2_status, f_t3_status,
    f_t3_fences, f_t3_released, f_retry, f_termination,
};
void no_waits() { check(!event_sync_calls && !ctx_sync_calls, "no synchronization in Tiers 1-2"); }
void clean_rollback_owner(const std::shared_ptr<Backing>& owner) {
    check(!owner->retiring && !owner->segmented->error() && !owner->segmented_error,
          "owner healthy after clean rollback");
    const auto spans = owner->ledger.snapshot();
    check(!spans.reserved_count && !spans.leased && !spans.quarantined, "lease cancelled, nothing published");
}

// Rule and observation cache, independent of the pool.
static_assert(local_ceiling_admits(0, 9000, 9000, 0), "unobserved budget never refuses");
static_assert(local_ceiling_admits(8000, 7000, 1000, 0), "exactly at the budget admits");
static_assert(!local_ceiling_admits(8000, 7000, 1001, 0), "above the budget refuses");
static_assert(!local_ceiling_admits(8000, 6000, 1024, 1000), "reserve kept free below the budget");
static_assert(!local_ceiling_admits(8000, 9000, 0, 0), "usage already above the budget refuses");
static_assert(!local_ceiling_admits(8000, 0, 0, 8000), "reserve at the budget refuses");
static_assert(!local_ceiling_admits(8000, 7000, UINT64_MAX, 0), "no overflow on a huge request");

std::array<uint64_t, 6> ceiling_stats() {
    std::array<uint64_t, 6> out{}; out.fill(99);
    check(ddo_exp_local_ceiling_stats_v1(out.data(), out.size()) == 0, "ceiling stats readable");
    return out;
}
enum CeilingField : size_t { c_enabled, c_reserve, c_refusals, c_soft, c_unobserved, c_arena };
// Cold configuration after reset; counters restart for each case.
void ceiling(bool enabled, uint64_t reserve = 0) {
    local_ceiling_refusals = 0; local_ceiling_soft_retries = 0;
    local_ceiling_unobserved = 0; local_ceiling_arena_reliefs = 0;
    check(ddo_exp_configure_local_ceiling(enabled ? 1 : 0, reserve) == 0, "cold ceiling configuration");
    fixture_memory_query_ok = true;
}
void budget(uint64_t local_budget, uint64_t local_usage) {
    fixture_local_budget = local_budget; fixture_local_usage = local_usage;
    local_ceiling_observation.invalidate();
}

int main() {
    try {
        // Observation cache: admitted bytes accumulate inside one window, a
        // refusal forces a fresh query, and an unobserved budget never refuses.
        {
            LocalCeilingObservation cache;
            size_t queries = 0;
            uint64_t usage = 6000;
            auto query = [&](uint64_t& b, uint64_t& u) { ++queries; b = 8000; u = usage; return true; };
            check(cache.decide(10, 100, 1024, 0, query) == LocalCeilingDecision::admit, "first unit admitted");
            check(cache.decide(20, 100, 1024, 0, query) == LocalCeilingDecision::refuse && queries == 1,
                  "admitted bytes count against the cached usage");
            usage = 1000;
            check(cache.decide(30, 100, 1024, 0, query) == LocalCeilingDecision::admit && queries == 2,
                  "refusal invalidates the observation");
            check(cache.decide(200, 100, 1024, 0, query) == LocalCeilingDecision::admit && queries == 3,
                  "stale observation is queried again");
            auto failed = [&](uint64_t&, uint64_t&) { ++queries; return false; };
            check(cache.decide(400, 100, 1u << 30, 0, failed) == LocalCeilingDecision::unobserved,
                  "failed query is unobserved, never a refusal");
        }
        std::cout << "PASS ceiling rule and observation cache\n";

        // Cold configuration contract.
        reset();
        check(ddo_exp_configure_local_ceiling(2, 0) == 1, "invalid mode refused");
        check(ddo_exp_configure_local_ceiling(1, (4ull << 30) + 1) == 1, "oversized reserve refused");
        ceiling(true, 512);
        auto configured = ceiling_stats();
        check(configured[c_enabled] == 1 && configured[c_reserve] == 512, "configuration reported");
        enable(); budget(8000, 1000);
        auto first = allocate(fixture_page);
        check(first != nullptr, "admitted allocation");
        check(ddo_exp_configure_local_ceiling(0, 0) == 1, "configuration refused after the first allocation");
        retire(first); closed();
        std::cout << "PASS cold configuration\n";

        // Disabled: an over-budget request reaches the Driver unchanged.
        reset(); ceiling(false); enable(); budget(8000, 7900);
        auto disabled = allocate(fixture_page);
        check(disabled && native_creates == 1, "disabled ceiling never refuses");
        auto off = ceiling_stats();
        check(off[c_enabled] == 0 && off[c_refusals] == 0 && off[c_soft] == 0, "disabled counters stay zero");
        check(!local_ceiling_arena_over_budget(0, fixture_page), "disabled arena check");
        retire(disabled); closed();
        std::cout << "PASS disabled ceiling unchanged\n";

        // Within the budget: no refusal and no transaction.
        reset(); ceiling(true); enable(); budget(8000, 1000);
        auto within = allocate(fixture_page);
        check(within && native_creates == 1 && ceiling_stats()[c_refusals] == 0, "within budget admitted");
        check(refusal_record()[f_available] == 0, "no capacity transaction within the budget");
        retire(within); closed();
        std::cout << "PASS within budget\n";

        // Above the budget: refused before the Driver, the transaction evicts
        // unpinned arena pages, and its single retry reaches the Driver.
        reset(); ceiling(true); enable(); budget(8000, 7500); arena_pages = 3;
        auto evicted = allocate(fixture_page);
        auto t2 = refusal_record();
        check(evicted != nullptr, "refused request satisfied after release");
        check(native_creates == 1, "the refused creation never called the Driver");
        check(t2[f_operation] == 1 && t2[f_first] == static_cast<uint64_t>(CUDA_ERROR_OUT_OF_MEMORY)
              && t2[f_t2_evictions] == 1 && arena_pages == 2 && t2[f_retry] == 1
              && t2[f_termination] == term_satisfied, "Tier 2 evicts the deficit, one retry");
        auto evicted_stats = ceiling_stats();
        check(evicted_stats[c_refusals] == 1 && evicted_stats[c_soft] == 0, "one refusal, no soft retry");
        no_waits(); retire(evicted); closed();
        std::cout << "PASS refusal releases arena pages before the retry\n";

        // Reserve: refused while usage plus the request stays under the budget.
        reset(); ceiling(true, 1000); enable(); budget(8000, 6000); arena_pages = 1;
        auto reserved = allocate(fixture_page);
        check(reserved && ceiling_stats()[c_refusals] == 1 && arena_pages == 0, "reserve below the budget enforced");
        retire(reserved); closed();
        std::cout << "PASS reserve\n";

        // Nothing releasable: the soft retry hands the request to the Driver.
        reset(); ceiling(true); enable(); budget(8000, 7900);
        auto soft = allocate(fixture_page);
        auto none_released = refusal_record();
        check(soft != nullptr && native_creates == 1, "soft retry satisfied by the Driver");
        check(none_released[f_termination] == term_no_release, "transaction released nothing");
        auto soft_stats = ceiling_stats();
        check(soft_stats[c_refusals] == 1 && soft_stats[c_soft] == 1, "soft retry counted");
        retire(soft); closed();
        std::cout << "PASS soft retry when nothing is releasable\n";

        // A real Driver refusal on the retry is final: no second retry.
        reset(); ceiling(true); enable(); budget(8000, 7900); arena_pages = 2;
        native_fault = "create"; native_error = CUDA_ERROR_OUT_OF_MEMORY; native_fault_remaining = SIZE_MAX;
        check(!allocate(fixture_page), "real refusal after release fails");
        auto real = refusal_record();
        check(real[f_retry] == 2 && real[f_termination] == term_retry_refused && native_creates == 1,
              "one Driver attempt, retry refused");
        check(ceiling_stats()[c_soft] == 0, "no soft retry after a real Driver refusal");
        native_fault.clear(); clean_rollback_owner(backings[0]); closed();
        std::cout << "PASS real Driver refusal stays final\n";

        // Unobserved budget: never refuses, counted.
        reset(); ceiling(true); enable(); budget(8000, 7900); fixture_memory_query_ok = false;
        auto unobserved_ptr = allocate(fixture_page);
        auto unobserved_stats = ceiling_stats();
        check(unobserved_ptr && native_creates == 1 && unobserved_stats[c_refusals] == 0
              && unobserved_stats[c_unobserved] >= 1, "unobserved budget admits");
        fixture_memory_query_ok = true; retire(unobserved_ptr); closed();
        std::cout << "PASS unobserved budget admits\n";

        // Arena pages: relief requested above the budget, never a refusal.
        reset(); ceiling(true); budget(8000, 7900);
        check(local_ceiling_arena_over_budget(0, fixture_page) && ceiling_stats()[c_arena] == 1,
              "arena relief above the budget");
        budget(8000, 1000);
        check(!local_ceiling_arena_over_budget(0, fixture_page) && ceiling_stats()[c_arena] == 1,
              "no arena relief within the budget");
        std::cout << "PASS arena relief decision\n";

        reset(); check(ddo_exp_configure_local_ceiling(0, 256ull << 20) == 0, "restore default");
        check(!GetModuleHandleW(L"nvcuda.dll") && !GetModuleHandleW(L"cudart64_13.dll"), "no GPU library loaded");
        std::cout << "PASS local budget ceiling CPU contracts; checks=" << checks << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n'; reset(); return 1;
    }
}
