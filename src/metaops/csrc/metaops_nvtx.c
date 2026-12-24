#define _GNU_SOURCE
#include "metaops_nvtx.h"
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>

#if defined(__has_include)
# if __has_include(<nvtx3/nvToolsExt.h>)
#  include <nvtx3/nvToolsExt.h>
#  define METAOPS_HAVE_NVTX3 1
# endif
#endif
#ifndef METAOPS_HAVE_NVTX3
# define METAOPS_HAVE_NVTX3 0
#endif

#if METAOPS_HAVE_NVTX3
static pthread_once_t once = PTHREAD_ONCE_INIT;
static nvtxDomainHandle_t domains[4];
static __thread uint64_t sequence;
static int enabled;
static void after_fork(void) { sequence = 0; }
static void initialize(void) {
    const char *configured = getenv("METAOPS_CUDA_NVTX");
    const char *profiled = getenv("IS_PROCESS_PROFILED_BY_NSYS");
    enabled = configured ? atoi(configured) != 0 : profiled && atoi(profiled) != 0;
    if (!enabled) return;
    domains[1] = nvtxDomainCreateA("metaops.driver");
    domains[2] = nvtxDomainCreateA("metaops.runtime");
    domains[3] = nvtxDomainCreateA("metaops.library");
    for (unsigned d = 1; d < 4; ++d) {
        nvtxDomainNameCategoryA(domains[d], 1, "api_range");
        nvtxDomainNameCategoryA(domains[d], 2, "return_value");
        nvtxDomainNameCategoryA(domains[d], 3, "return_pointer");
        nvtxDomainNameCategoryA(domains[d], 4, "diagnostic");
    }
    pthread_atfork(NULL, NULL, after_fork);
}
static nvtxEventAttributes_t attributes(const char *name, uint32_t category) {
    nvtxEventAttributes_t a = {0};
    a.version = NVTX_VERSION;
    a.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    a.category = category;
    a.messageType = NVTX_MESSAGE_TYPE_ASCII;
    a.message.ascii = name;
    return a;
}
#endif

uint64_t metaops_nvtx_enter(const char *name, unsigned domain) {
    int saved_errno = errno;
    uint64_t id = 0;
#if METAOPS_HAVE_NVTX3
    pthread_once(&once, initialize);
    if (enabled && domain > 0 && domain < 4) {
        id = ++sequence;
        nvtxEventAttributes_t a = attributes(name, 1);
        a.payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
        a.payload.ullValue = id;
        nvtxDomainRangePushEx(domains[domain], &a);
    }
#else
    (void)name; (void)domain;
#endif
    errno = saved_errno;
    return id;
}
void metaops_nvtx_exit(unsigned domain, uint64_t id, int64_t result, int pointer_result) {
    int saved_errno = errno;
#if METAOPS_HAVE_NVTX3
    if (id && enabled && domain > 0 && domain < 4) {
        char message[48];
        snprintf(message, sizeof(message), "exit/%" PRIu64, id);
        nvtxEventAttributes_t a = attributes(message, pointer_result ? 3 : 2);
        a.payloadType = NVTX_PAYLOAD_TYPE_INT64;
        a.payload.llValue = result;
        nvtxDomainMarkEx(domains[domain], &a);
        nvtxDomainRangePop(domains[domain]);
    }
#else
    (void)domain; (void)id; (void)result; (void)pointer_result;
#endif
    errno = saved_errno;
}
void metaops_nvtx_unresolved_symbol(const char *name) {
    int saved_errno = errno;
#if METAOPS_HAVE_NVTX3
    pthread_once(&once, initialize);
    if (enabled) {
        nvtxEventAttributes_t a = attributes(name, 4);
        a.payloadType = NVTX_PAYLOAD_TYPE_INT32;
        a.payload.iValue = 801;
        nvtxDomainMarkEx(domains[1], &a);
    }
#else
    (void)name;
#endif
    errno = saved_errno;
}
void metaops_nvtx_unsupported_call(void) {
    metaops_nvtx_unresolved_symbol("unsupported_driver_call");
}
