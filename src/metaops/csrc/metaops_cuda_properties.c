/* Optional typed device properties for builds using installed CUDA headers. */
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <string.h>

void metaops_fill_typed_device_properties(void *raw, const char *name, int major,
                                         int minor, int sms, size_t memory,
                                         int l2, int device) {
    struct cudaDeviceProp *p = raw;
    memset(p, 0, sizeof(*p));
    snprintf(p->name, sizeof(p->name), "%s", name);
    p->uuid.bytes[0] = 0x4d;
    p->uuid.bytes[1] = (char)device;
    p->totalGlobalMem = memory;
    p->sharedMemPerBlock = 49152;
    p->regsPerBlock = 65536;
    p->warpSize = 32;
    p->maxThreadsPerBlock = 1024;
    p->maxThreadsDim[0] = p->maxThreadsDim[1] = 1024;
    p->maxThreadsDim[2] = 64;
    p->maxGridSize[0] = 2147483647;
    p->maxGridSize[1] = p->maxGridSize[2] = 65535;
    p->major = major; p->minor = minor;
    p->multiProcessorCount = sms;
    p->canMapHostMemory = 1;
    p->concurrentKernels = 1;
    p->pciBusID = device;
    p->asyncEngineCount = 5;
    p->unifiedAddressing = 1;
    p->l2CacheSize = l2;
    p->maxThreadsPerMultiProcessor = 2048;
    p->sharedMemPerMultiprocessor = 233472;
    p->regsPerMultiprocessor = 65536;
    p->managedMemory = 1;
    p->sharedMemPerBlockOptin = 232448;
    p->maxBlocksPerMultiProcessor = 32;
    p->reservedSharedMemPerBlock = 1024;
    p->memoryPoolsSupported = 1;
}
