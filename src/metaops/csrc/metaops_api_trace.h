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
static void *metaops_vendor_symbol(const char *name, int *enabled);
static void metaops_vendor_completed(const char *name, int status);
static int metaops_vendor_unavailable(const char *name);
static int metaops_vendor_lifecycle_enter(const char *name);
static void metaops_vendor_lifecycle_leave(int locked);
#define METAOPS_LIBRARY(ret, name, signature, arguments) \
    static ret metaops_impl_##name signature; \
    ret name signature { \
        int enabled = 0; \
        void *symbol = metaops_vendor_symbol(#name, &enabled); \
        MetaOpsRange range = metaops_nvtx_enter(#name, 3); \
        ret metaops_result; \
        if (enabled) { \
            ret (*vendor) signature = (ret (*) signature)symbol; \
            int locked = metaops_vendor_lifecycle_enter(#name); \
            metaops_result = vendor ? vendor arguments : (ret)metaops_vendor_unavailable(#name); \
            metaops_vendor_lifecycle_leave(locked); \
            metaops_vendor_completed(#name, (int)metaops_result); \
        } else metaops_result = metaops_impl_##name arguments; \
        metaops_nvtx_exit(3, range, (int64_t)(intptr_t)metaops_result, 0); \
        return metaops_result; \
    } \
    static ret metaops_impl_##name signature
#endif
