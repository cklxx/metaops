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
# elif __has_include("/usr/local/cuda/include/nvtx3/nvToolsExt.h")
#  include "/usr/local/cuda/include/nvtx3/nvToolsExt.h"
#  define METAOPS_HAVE_NVTX3 1
# endif
#endif
#ifndef METAOPS_HAVE_NVTX3
# define METAOPS_HAVE_NVTX3 0
#endif

#if METAOPS_HAVE_NVTX3
static pthread_once_t config_once = PTHREAD_ONCE_INIT;
static pthread_once_t domains_once = PTHREAD_ONCE_INIT;
static nvtxDomainHandle_t domains[4];
static __thread uint64_t sequence;
static int enabled, emit_exits;
static unsigned generation;

/* Do not call into the profiler from an atfork handler. The first child
 * entry creates fresh domains. Inherited ranges must never pop a child range. */
static void after_fork(void) {
    sequence = 0;
    generation++;
    domains_once = (pthread_once_t)PTHREAD_ONCE_INIT;
}
static void initialize(void) {
    const char *configured = getenv("METAOPS_CUDA_NVTX");
    const char *profiled = getenv("IS_PROCESS_PROFILED_BY_NSYS");
    enabled = configured ? atoi(configured) != 0 : profiled && atoi(profiled) != 0;
    const char *full = getenv("METAOPS_CUDA_NVTX_FULL");
    emit_exits = !full || strcmp(full, "0") != 0;
    if (enabled) pthread_atfork(NULL, NULL, after_fork);
}
static void create_domains(void) {
    domains[1] = nvtxDomainCreateA("metaops.driver");
    domains[2] = nvtxDomainCreateA("metaops.runtime");
    domains[3] = nvtxDomainCreateA("metaops.library");
    for (unsigned d = 1; d < 4; ++d) {
        if (!domains[d]) continue;
        nvtxDomainNameCategoryA(domains[d], 1, "api_range");
        nvtxDomainNameCategoryA(domains[d], 2, "return_value");
        nvtxDomainNameCategoryA(domains[d], 3, "return_pointer");
        nvtxDomainNameCategoryA(domains[d], 4, "diagnostic");
    }
}
static nvtxDomainHandle_t get_domain(unsigned domain) {
    pthread_once(&config_once, initialize);
    if (!enabled || domain == 0 || domain >= 4) return NULL;
    pthread_once(&domains_once, create_domains);
    return domains[domain];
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

MetaOpsRange metaops_nvtx_enter(const char *name, unsigned domain) {
    int saved_errno = errno;
    MetaOpsRange range = {0};
#if METAOPS_HAVE_NVTX3
    nvtxDomainHandle_t handle = get_domain(domain);
    if (handle) {
        range.sequence = ++sequence;
        range.generation = generation;
        nvtxEventAttributes_t a = attributes(name, 1);
        a.payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
        a.payload.ullValue = range.sequence;
        nvtxDomainRangePushEx(handle, &a);
    }
#else
    (void)name; (void)domain;
#endif
    errno = saved_errno;
    return range;
}

void metaops_nvtx_exit(unsigned domain, MetaOpsRange range, int64_t result, int pointer_result) {
    int saved_errno = errno;
#if METAOPS_HAVE_NVTX3
    if (range.sequence && range.generation == generation && domain > 0 && domain < 4 && domains[domain]) {
        if (emit_exits) {
            char message[48];
            snprintf(message, sizeof(message), "exit/%" PRIu64, range.sequence);
            nvtxEventAttributes_t a = attributes(message, pointer_result ? 3 : 2);
            a.payloadType = NVTX_PAYLOAD_TYPE_INT64;
            a.payload.llValue = result;
            nvtxDomainMarkEx(domains[domain], &a);
        }
        nvtxDomainRangePop(domains[domain]);
    }
#else
    (void)domain; (void)range; (void)result; (void)pointer_result;
#endif
    errno = saved_errno;
}

static void driver_diagnostic(const char *name, int status) {
    int saved_errno = errno;
#if METAOPS_HAVE_NVTX3
    nvtxDomainHandle_t handle = get_domain(1);
    if (handle) {
        nvtxEventAttributes_t a = attributes(name, 4);
        a.payloadType = NVTX_PAYLOAD_TYPE_INT32;
        a.payload.iValue = status;
        nvtxDomainMarkEx(handle, &a);
    }
#else
    (void)name; (void)status;
#endif
    errno = saved_errno;
}
void metaops_nvtx_unresolved_symbol(const char *name) {
    driver_diagnostic(name, 801);
}
void metaops_nvtx_unsupported_call(int status) {
    driver_diagnostic("unsupported_driver_call", status);
}
