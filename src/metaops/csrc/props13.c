// Use installed CUDA 13 headers in their own translation unit to avoid fake type conflicts.
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <string.h>
#if CUDART_VERSION < 13000 || CUDART_VERSION >= 14000
#error "CUDA 13 headers required"
#endif
void fill_props13(void *out, int dev, const char *name, size_t total, int major, int minor, int sms, int l2) {
    struct cudaDeviceProp *d = out;
    memset(d, 0, sizeof(*d));
    snprintf(d->name, sizeof(d->name), "%s", name);
    d->uuid.bytes[0]=0x4d; d->uuid.bytes[1]=(char)dev;
    d->totalGlobalMem=total; d->sharedMemPerBlock=49152; d->regsPerBlock=65536;
    d->warpSize=32; d->maxThreadsPerBlock=1024;
    d->maxThreadsDim[0]=d->maxThreadsDim[1]=1024; d->maxThreadsDim[2]=64;
    d->maxGridSize[0]=2147483647; d->maxGridSize[1]=d->maxGridSize[2]=65535;
    d->major=major; d->minor=minor; d->multiProcessorCount=sms;
    d->canMapHostMemory=d->concurrentKernels=d->unifiedAddressing=1;
    d->pciBusID=dev; d->asyncEngineCount=5; d->memoryBusWidth=6144;
    d->l2CacheSize=l2; d->maxThreadsPerMultiProcessor=2048;
    d->sharedMemPerMultiprocessor=233472; d->regsPerMultiprocessor=65536;
    d->managedMemory=1; d->sharedMemPerBlockOptin=232448;
    d->maxBlocksPerMultiProcessor=32; d->reservedSharedMemPerBlock=1024;
    d->memoryPoolsSupported=1;
}
