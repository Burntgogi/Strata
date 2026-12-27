// Linux CPU-only, from engine/src/nemochonk/ncx:
// c++ -std=c++17 -Itests/elastic_stub tests/elastic_remap.cpp -o remap && ./remap
// Run with NCX_EKV_MEMSET and NCX_EKV_CHUNK unset.
#define STRATA_USE_HIP 1
#include "../ncx_elastic_hip.hpp"

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    CHECK(!std::getenv("NCX_EKV_MEMSET"));
    ncx::ElasticBuf b;
    const size_t size = b.chunk_size();
    CHECK(b.reserve(0, size));
    CHECK(b.ensure(size));
    CHECK(stub::attempts == 0);

    // Even though the remap succeeded, ensure must not publish an unflushed mapping.
    b.trim(0);
    stub::fail_allocations = 2;
    CHECK(!b.ensure(size));
    CHECK(stub::attempts == 2);
    CHECK(b.ensure(size));  // retry with no additional mapping
    CHECK(stub::attempts == 3);
    CHECK(b.ensure(size));
    CHECK(stub::attempts == 3);

    b.trim(0);
    bool pending = false;
    CHECK(b.ensure(size, &pending));
    CHECK(pending && stub::attempts == 3);
    stub::fail_allocations = 1;
    CHECK(ncx::ElasticBuf::flush_tlb());
    b.mark_flushed();
    CHECK(stub::attempts == 5);
    pending = false;
    CHECK(b.ensure(size, &pending));
    CHECK(!pending);

    // Enabling memset forces an immediate flush even for a caller requesting deferral.
#ifdef _WIN32
    CHECK(_putenv_s("NCX_EKV_MEMSET", "1") == 0);
#else
    CHECK(setenv("NCX_EKV_MEMSET", "1", 1) == 0);
#endif
    b.trim(0);
    stub::fail_allocations = 2;
    CHECK(!b.ensure(size, &pending));
    CHECK(!pending && stub::writes == 0 && stub::attempts == 7);
    b.trim(0);
    stub::fail_sync = true;
    CHECK(!b.ensure(size, &pending));
    CHECK(stub::writes == 1 && stub::attempts == 8);
    b.release();
    std::puts("elastic remap checks passed");
}
