/* One public API range; private forwarding never creates another entry. */
#ifndef METAOPS_API_TRACE_H
#define METAOPS_API_TRACE_H
#include "metaops_nvtx.h"

/* Internal forwarding uses private helpers: one record per public entry. */
#define METAOPS_API(ret, name, domain, signature, arguments) \
    static ret metaops_impl_##name signature; \
    ret name signature { \
        uint64_t trace_id = metaops_nvtx_enter(#name, domain); \
        ret result = metaops_impl_##name arguments; \
        metaops_nvtx_exit(domain, trace_id, (int64_t)(intptr_t)result, 0); \
        return result; \
    } \
    static ret metaops_impl_##name signature

#define METAOPS_API_STRING(name, domain, signature, arguments) \
    static const char *metaops_impl_##name signature; \
    const char *name signature { \
        uint64_t trace_id = metaops_nvtx_enter(#name, domain); \
        const char *result = metaops_impl_##name arguments; \
        metaops_nvtx_exit(domain, trace_id, (int64_t)(intptr_t)result, 1); \
        return result; \
    } \
    static const char *metaops_impl_##name signature
#define METAOPS_LIBRARY(ret, name, signature, arguments) \
    static ret metaops_impl_##name signature; \
    ret name signature { \
        uint64_t trace_id = metaops_nvtx_enter(#name, 3); \
        ret result = metaops_impl_##name arguments; \
        metaops_nvtx_exit(3, trace_id, (int64_t)(intptr_t)result, 0); \
        return result; \
    } \
    static ret metaops_impl_##name signature
#endif
