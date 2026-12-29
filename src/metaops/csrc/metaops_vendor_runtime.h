/* Isolated CUDA Runtime host ABI compatibility. Unknown tables fail closed. */
static int vendor_export_fail(void) { return 801; }
static int vendor_primary_context(void **ctx, int dev) {

    if (!ctx)
        return 1;
    if (dev < 0 || dev >= g_num_gpus)
        return 101;
    *ctx = (void *)(uintptr_t)(0x2000 + dev);
    return 0;
}
static int vendor_module(void **module, const void *image) { return vendor_load_image(module, image); }
static int vendor_module_ext(void **module, const void *image, void *a, void *b, unsigned c) {
    (void)a;
    (void)b;
    (void)c;
    return vendor_module(module, image);
}
static int vendor_module_ext2(const void *image, void **module, void *a, void *b, unsigned c) {
    return vendor_module_ext(module, image, a, b, c);
}
static void *vendor_cudart[13] = {(void *)(13 * sizeof(void *)),
                                  vendor_module,
                                  vendor_primary_context,
                                  vendor_export_fail,
                                  vendor_export_fail,
                                  vendor_export_fail,
                                  vendor_module_ext,
                                  vendor_export_fail,
                                  vendor_module_ext2,
                                  vendor_export_fail,
                                  vendor_export_fail,
                                  vendor_export_fail,
                                  vendor_export_fail};
static void vendor_buffer(void **ptr, size_t *size) {
    static unsigned char buffer[4096] = {[0xcc] = 1};
    if (ptr)
        *ptr = buffer;
    if (size)
        *size = sizeof(buffer);
}
/* CUDA runtime callback ABI used by CUDA 12/13. The callback runs even
 * when a zero-byte operation never reaches the driver. */
static __thread MetaOpsRange vendor_runtime_range;
static __thread int vendor_runtime_active;
static void vendor_callback(unsigned cbid, const void *data) {
    if (cbid != 51 && cbid != 235)
        return; /* cudaMemsetAsync, including per-thread stream ABI */
    const unsigned char *p = data;
    unsigned phase;
    void *params;
    memcpy(&phase, p + 84, 4);
    memcpy(&params, p + 56, 8);
    if (!params)
        return;
    if (!phase) {
        vendor_runtime_range = metaops_nvtx_enter("cudaMemsetAsync", 2);
        vendor_runtime_active = 1;
        record_api_call("cudaMemsetAsync");
        if (g_trace) {
            size_t bytes;
            int value;
            void *stream;
            memcpy(&bytes, (const char *)params + 16, 8);
            memcpy(&value, (const char *)params + 8, 4);
            memcpy(&stream, (const char *)params + 24, 8);
            fprintf(stderr, "[metaops_cuda] vendor cudaMemsetAsync bytes=%zu value=%d stream=%p\n", bytes,
                    value, stream);
        }
    } else if (vendor_runtime_active) {
        const int *status;
        memcpy(&status, p + 40, 8);
        metaops_nvtx_exit(2, vendor_runtime_range, status ? *status : 0, 0);
        vendor_runtime_active = 0;
    }
}
static int vendor_stream_id(void *tls, void *stream, unsigned *id) {
    (void)tls;
    (void)stream;
    if (id)
        *id = 0;
    return 0;
}
static int vendor_context_id(void *tls, unsigned *id) {
    (void)tls;
    if (id)
        *id = 0;
    return 0;
}
static void *vendor_tools[7] = {
    (void *)(7 * sizeof(void *)), vendor_callback, vendor_buffer, vendor_stream_id, vendor_context_id,
    vendor_export_fail,           vendor_buffer};
static int vendor_tls_get(void **out) {
    static __thread unsigned char slot[64];
    if (!out)
        return 1;
    *out = slot;
    return 0;
}
static void *vendor_tls[4] = {(void *)(4 * sizeof(void *)), vendor_export_fail, vendor_tls_get,
                              vendor_export_fail};
typedef struct VendorStorage {
    void *ctx, *key, *value;
    struct VendorStorage *next;
} VendorStorage;
static VendorStorage *vendor_storage;
static pthread_mutex_t vendor_storage_mu = PTHREAD_MUTEX_INITIALIZER;
static int vendor_storage_put(void *ctx, void *key, void *value, void *dtor) {
    (void)dtor;
    if (!key)
        return 1;
    pthread_mutex_lock(&vendor_storage_mu);
    VendorStorage *p = vendor_storage;
    while (p && (p->ctx != ctx || p->key != key))
        p = p->next;
    if (!p) {
        p = calloc(1, sizeof(*p));
        if (p) {
            p->ctx = ctx;
            p->key = key;
            p->next = vendor_storage;
            vendor_storage = p;
        }
    }
    if (p)
        p->value = value;
    pthread_mutex_unlock(&vendor_storage_mu);
    return p ? 0 : 2;
}
static int vendor_storage_delete(void *ctx, void *key) {
    pthread_mutex_lock(&vendor_storage_mu);
    VendorStorage **p = &vendor_storage;
    while (*p && ((*p)->ctx != ctx || (*p)->key != key))
        p = &(*p)->next;
    VendorStorage *old = *p;
    if (old)
        *p = old->next;
    pthread_mutex_unlock(&vendor_storage_mu);
    free(old);
    return old ? 0 : 1;
}
static int vendor_storage_get(void **out, void *ctx, void *key) {
    if (!out)
        return 1;
    pthread_mutex_lock(&vendor_storage_mu);
    VendorStorage *p = vendor_storage;
    while (p && (p->ctx != ctx || p->key != key))
        p = p->next;
    *out = p ? p->value : NULL;
    pthread_mutex_unlock(&vendor_storage_mu);
    return p ? 0 : 1;
}
static void *vendor_storage_table[4] = {vendor_storage_put, vendor_storage_delete, vendor_storage_get,
                                        vendor_export_fail};
static int vendor_context_check(void *ctx, unsigned *flags, const void **out) {
    (void)ctx;
    if (flags)
        *flags = 0;
    if (out)
        *out = NULL;
    return 0;
}
static unsigned vendor_check3(void) { return 0; }
static void *vendor_checks[4] = {(void *)(4 * sizeof(void *)), vendor_export_fail, vendor_context_check,
                                 vendor_check3};
#include "metaops_vendor_integrity.h"
static int vendor_tls_device(void *tls, int *device) {
    (void)tls;
    if (!device)
        return 1;
    *device = t_current_device;
    return 0;
}
static void *vendor_tools2[5] = {(void *)(5 * sizeof(void *)), vendor_export_fail, vendor_export_fail,
                                 vendor_export_fail, vendor_tls_device};
static int vendor_export(const void **table, const void *uuid) {
    /* These private callback layouts have been verified on x86-64 only. */
    if (sizeof(void *) != 8) {
        *table = NULL;
        return 801;
    }
#if !defined(__x86_64__)
    *table = NULL;
    return 801;
#endif
    static const unsigned char runtime_id[16] = {0x6b, 0xd5, 0xfb, 0x6c, 0x5b, 0xf4, 0xe7, 0x4a,
                                                 0x89, 0x87, 0xd9, 0x39, 0x12, 0xfd, 0x9d, 0xf9};
    static const unsigned char tls_id[16] = {0x42, 0xd8, 0x5a, 0x81, 0x23, 0xf6, 0xcb, 0x47,
                                             0x82, 0x98, 0xf6, 0xe7, 0x8a, 0x3a, 0xec, 0xdc};
    static const unsigned char tools_id[16] = {0xa0, 0x94, 0x79, 0x8c, 0x2e, 0x74, 0x2e, 0x74,
                                               0x93, 0xf2, 0x08, 0x00, 0x20, 0x0c, 0x0a, 0x66};
    static const unsigned char storage_id[16] = {0xc6, 0x93, 0x33, 0x6e, 0x11, 0x21, 0xdf, 0x11,
                                                 0xa8, 0xc3, 0x68, 0xf3, 0x55, 0xd8, 0x95, 0x93};
    static const unsigned char checks_id[16] = {0x26, 0x3e, 0x88, 0x60, 0x7c, 0xd2, 0x61, 0x43,
                                                0x92, 0xf6, 0xbb, 0xd5, 0x00, 0x6d, 0xfa, 0x7e};
    static const unsigned char integrity_id[16] = {0xd4, 0x08, 0x20, 0x55, 0xbd, 0xe6, 0x70, 0x4b,
                                                   0x8d, 0x34, 0xba, 0x12, 0x3c, 0x66, 0xe1, 0xf2};
    static const unsigned char tools2_id[16] = {0x21, 0x31, 0x8c, 0x60, 0x97, 0x14, 0x32, 0x48,
                                                0x8c, 0xa6, 0x41, 0xff, 0x73, 0x24, 0xc8, 0xf2};
    if (!memcmp(uuid, runtime_id, 16)) {
        *table = vendor_cudart;
        return 0;
    }
    if (!memcmp(uuid, tls_id, 16)) {
        *table = vendor_tls;
        return 0;
    }
    if (!memcmp(uuid, tools_id, 16)) {
        *table = vendor_tools;
        return 0;
    }
    if (!memcmp(uuid, storage_id, 16)) {
        *table = vendor_storage_table;
        return 0;
    }
    if (!memcmp(uuid, checks_id, 16)) {
        *table = vendor_checks;
        return 0;
    }
    if (!memcmp(uuid, integrity_id, 16)) {
        *table = vendor_integrity_table;
        return 0;
    }
    if (!memcmp(uuid, tools2_id, 16)) {
        *table = vendor_tools2;
        return 0;
    }
    *table = NULL;
    return 801;
}
