/* API observation belongs to the interposer, never to the inference framework. */
#ifndef METAOPS_NVTX_H
#define METAOPS_NVTX_H
#include <stdint.h>
uint64_t metaops_nvtx_enter(const char *name, unsigned domain);
void metaops_nvtx_exit(unsigned domain, uint64_t sequence, int64_t result, int pointer_result);
void metaops_nvtx_unresolved_symbol(const char *name);
void metaops_nvtx_unsupported_call(void);
#endif
