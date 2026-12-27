#pragma once
// Test-only host stand-in. Only the elastic remap test adds this directory to its include path.
#include <cstdlib>
#include <cstring>

using hipMemGenericAllocationHandle_t = void*;
struct hipMemLocation { int type, id; };
struct hipMemAllocationProp { int type; hipMemLocation location; };
struct hipMemAccessDesc { hipMemLocation location; int flags; };
enum { hipSuccess, hipMemAllocationTypePinned, hipMemLocationTypeDevice, hipMemAllocationGranularityMinimum,
       hipMemAccessFlagsProtReadWrite, hipMemcpyHostToDevice, hipMemcpyDeviceToHost,
       hipDeviceAttributeVirtualMemoryManagementSupported };

namespace stub {
inline int fail_allocations = 0;
inline int attempts = 0;
inline int writes = 0;
inline bool fail_sync = false;
}

inline int hipMalloc(void** p, size_t bytes) {
    ++stub::attempts;
    if (stub::fail_allocations > 0) {
        --stub::fail_allocations;
        return 1;
    }
    *p = std::malloc(bytes);
    return *p ? hipSuccess : 1;
}
inline int hipFree(void* p) { std::free(p); return hipSuccess; }
inline int hipGetLastError() { return hipSuccess; }
inline int hipMemGetAllocationGranularity(size_t* n, const hipMemAllocationProp*, int) {
    *n = 65536;
    return hipSuccess;
}
inline int hipMemAddressReserve(void** p, size_t bytes, size_t, void*, unsigned long long) {
    *p = std::malloc(bytes);
    return *p ? hipSuccess : 1;
}
inline int hipMemAddressFree(void* p, size_t) { return hipFree(p); }
inline int hipMemCreate(void** h, size_t, const hipMemAllocationProp*, unsigned long long) {
    *h = std::malloc(1);
    return *h ? hipSuccess : 1;
}
inline int hipMemRelease(void* h) { return hipFree(h); }
inline int hipMemMap(void*, size_t, size_t, void*, unsigned long long) { return hipSuccess; }
inline int hipMemUnmap(void*, size_t) { return hipSuccess; }
inline int hipMemSetAccess(void*, size_t, const hipMemAccessDesc*, size_t) { return hipSuccess; }
inline int hipMemset(void* p, int value, size_t bytes) {
    ++stub::writes;
    std::memset(p, value, bytes);
    return hipSuccess;
}
inline int hipDeviceSynchronize() { return stub::fail_sync ? 1 : hipSuccess; }

// The device self-test is outside this host test.
int hipGetDevice(int*);
int hipSetDevice(int);
int hipDeviceGetAttribute(int*, int, int);
int hipMemcpy(void*, const void*, size_t, int);
