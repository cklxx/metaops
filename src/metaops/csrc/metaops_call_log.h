/* Lightweight host CUDA entry log. No CUDA toolkit or profiler ABI required. */
#ifndef METAOPS_CALL_LOG_H
#define METAOPS_CALL_LOG_H

void metaops_call_log_enter(const char *name, int domain);
void metaops_call_log_unresolved_driver_symbol(void);
/* Flush buffered records; this is not a completion footer. Returns errno or 0. */
int metaops_cuda_call_log_flush(void);
/* Optional role on the calling host thread: "main", "execute", or "other". */
int metaops_cuda_call_log_set_thread_role(const char *role);

/* Internal forwarding uses private helpers: one record per public entry. */
#define METAOPS_API(ret, name, domain, signature, arguments) \
    static ret metaops_impl_##name signature; \
    ret name signature { \
        metaops_call_log_enter(#name, domain); \
        return metaops_impl_##name arguments; \
    } \
    static ret metaops_impl_##name signature

#define METAOPS_API_STRING(name, domain, signature, arguments) \
    METAOPS_API(const char *, name, domain, signature, arguments)
#endif
