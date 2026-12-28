#ifndef METAOPS_API_TRACE_H
#define METAOPS_API_TRACE_H
#include "metaops_nvtx.h"

/* Keep event creation at the public entry and the implementation callable separately. */
#define METAOPS_TRACE_ENTRY(ret, name, domain, signature, arguments, pointer_result) \
    static ret metaops_impl_##name signature; \
    ret name signature { \
        MetaOpsRange range = metaops_nvtx_enter(#name, domain); \
        ret result = metaops_impl_##name arguments; \
        metaops_nvtx_exit(domain, range, (int64_t)(intptr_t)result, pointer_result); \
        return result; \
    } \
    static ret metaops_impl_##name signature

#define METAOPS_API(ret, name, domain, signature, arguments) \
    METAOPS_TRACE_ENTRY(ret, name, domain, signature, arguments, 0)
#define METAOPS_API_STRING(name, domain, signature, arguments) \
    METAOPS_TRACE_ENTRY(const char *, name, domain, signature, arguments, 1)
#define METAOPS_LIBRARY(ret, name, signature, arguments) \
    METAOPS_TRACE_ENTRY(ret, name, 3, signature, arguments, 0)
#endif
