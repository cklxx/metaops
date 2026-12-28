#ifndef METAOPS_NVTX_H
#define METAOPS_NVTX_H
#include <stdint.h>

typedef struct {
    uint64_t sequence;
    unsigned generation;
} MetaOpsRange;

MetaOpsRange metaops_nvtx_enter(const char *name, unsigned domain);
void metaops_nvtx_exit(unsigned domain, MetaOpsRange range, int64_t result, int pointer_result);
void metaops_nvtx_unresolved_symbol(const char *name);
void metaops_nvtx_unsupported_call(int status);
#endif
