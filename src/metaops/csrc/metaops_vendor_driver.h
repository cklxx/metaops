static __thread CUcontext vendor_ctx_stack[64];
static __thread unsigned vendor_ctx_depth;

/* Additional driver entry points required by vendor host planning.
 * Exporting an unsupported symbol never makes its invocation succeed. */
static int vendor_current_context_valid(void) {
    ensure_init();
    return !t_context_detached && t_current_device >= 0 && t_current_device < g_num_gpus;
}
METAOPS_API(CUresult, cuCtxGetLimit, 1, (size_t *value, int limit), (value, limit)) {
    if (!value)
        return 1;
    if (!vendor_current_context_valid())
        return 201; /* CUDA_ERROR_INVALID_CONTEXT */
    switch (limit) {
    case 1: /* CU_LIMIT_PRINTF_FIFO_SIZE */
        if (!g_printf_fifo_limit)
            return 2;
        pthread_mutex_lock(&g_state_mu);
        *value = g_printf_fifo_limit[t_current_device];
        pthread_mutex_unlock(&g_state_mu);
        if (!*value)
            *value = 1u << 20;
        break;
    case 5:
        *value = 32;
        break; /* L2 fetch granularity hint */
    case 7:
        *value = query_device_attr(97, t_current_device);
        break;
    case 8:
        *value = 0;
        break; /* Virtual contexts do not use CIG. */
    default:
        return 801;
    }
    return 0;
}
METAOPS_API(CUresult, cuCtxSetLimit, 1,
    (int limit, size_t value), (limit, value)) {
    if (limit != 1)
        return 801; /* CUDA_ERROR_NOT_SUPPORTED */
    if (!value)
        return 1;
    if (!vendor_current_context_valid())
        return 201; /* CUDA_ERROR_INVALID_CONTEXT */
    if (!g_printf_fifo_limit)
        return 2;
    pthread_mutex_lock(&g_state_mu);
    g_printf_fifo_limit[t_current_device] = value;
    pthread_mutex_unlock(&g_state_mu);
    return 0;
}
METAOPS_API(CUresult, cuCtxPopCurrent, 1, (void **ctx), (ctx)) {
    if (!ctx || !vendor_ctx_depth)
        return 201;
    *ctx = t_context_detached ? NULL : (void *)(uintptr_t)(0x2000 + t_current_device);
    CUcontext previous = vendor_ctx_stack[--vendor_ctx_depth];
    t_context_detached = previous == NULL;
    if (previous)
        t_current_device = (int)((uintptr_t)previous - 0x2000);
    return 0;
}
METAOPS_API(CUresult, cuCtxPopCurrent_v2, 1, (void **ctx), (ctx)) {
    if (!ctx || !vendor_ctx_depth)
        return 201;
    *ctx = t_context_detached ? NULL : (void *)(uintptr_t)(0x2000 + t_current_device);
    CUcontext previous = vendor_ctx_stack[--vendor_ctx_depth];
    t_context_detached = previous == NULL;
    if (previous)
        t_current_device = (int)((uintptr_t)previous - 0x2000);
    return 0;
}
METAOPS_API(CUresult, cuCtxPushCurrent, 1, (void *ctx), (ctx)) {
    if ((uintptr_t)ctx < 0x2000 || (uintptr_t)ctx >= (uintptr_t)(0x2000 + g_num_gpus))
        return 201;
    if (vendor_ctx_depth == 64)
        return 2;
    vendor_ctx_stack[vendor_ctx_depth++] =
        t_context_detached ? NULL : (void *)(uintptr_t)(0x2000 + t_current_device);
    t_context_detached = 0;
    t_current_device = (int)((uintptr_t)ctx - 0x2000);
    return 0;
}
METAOPS_API(CUresult, cuCtxPushCurrent_v2, 1, (void *ctx), (ctx)) {
    if ((uintptr_t)ctx < 0x2000 || (uintptr_t)ctx >= (uintptr_t)(0x2000 + g_num_gpus))
        return 201;
    if (vendor_ctx_depth == 64)
        return 2;
    vendor_ctx_stack[vendor_ctx_depth++] =
        t_context_detached ? NULL : (void *)(uintptr_t)(0x2000 + t_current_device);
    t_context_detached = 0;
    t_current_device = (int)((uintptr_t)ctx - 0x2000);
    return 0;
}
METAOPS_API(CUresult, cuKernelGetAttribute, 1, (int *out, int attr, void *kernel, int dev),
            (out, attr, kernel, dev)) {
    (void)dev;
    return metaops_impl_cuFuncGetAttribute(out, attr, kernel);
}
METAOPS_API(CUresult, cuKernelGetFunction, 1, (void **out, void *kernel), (out, kernel)) {
    if (!out)
        return 1;
    *out = kernel;
    return 0;
}
METAOPS_API(CUresult, cuKernelGetLibrary, 1, (void **out, void *kernel), (out, kernel)) {
    if (!out || !kernel)
        return 1;
    *out = ((VendorFunction *)kernel)->module;
    return 0;
}
METAOPS_API(CUresult, cuKernelSetAttribute, 1, (int attr, int value, void *kernel, int dev),
            (attr, value, kernel, dev)) {
    (void)dev;
    return metaops_impl_cuFuncSetAttribute(kernel, attr, value);
}
METAOPS_API(CUresult, cuLibraryGetKernel, 1, (void **out, void *lib, const char *name), (out, lib, name)) {
    return metaops_impl_cuModuleGetFunction(out, lib, name);
}
METAOPS_API(CUresult, cuLibraryLoadData, 1,
            (void **out, const void *image, void *jo, void *jv, unsigned nj, void *lo, void *lv, unsigned nl),
            (out, image, jo, jv, nj, lo, lv, nl)) {
    (void)jo;
    (void)jv;
    (void)nj;
    (void)lo;
    (void)lv;
    (void)nl;
    return vendor_load_image(out, image);
}
METAOPS_API(CUresult, cuLibraryUnload, 1, (void *lib), (lib)) { return metaops_impl_cuModuleUnload(lib); }

static int vendor_loading_mode(int *mode) {
    if (!mode)
        return 1;
    *mode = 1;
    return 0;
}
static int vendor_library_module(void **out, void *lib) {
    if (!out)
        return 1;
    *out = lib;
    return 0;
}
static int vendor_global(CUdeviceptr *out, size_t *bytes, void *lib, const char *name) {
    return vendor_global_address(out, bytes, lib, name);
}

METAOPS_API(CUresult, cuMemsetD8Async, 1, (CUdeviceptr ptr, unsigned char value, size_t size, void *stream),
            (ptr, value, size, stream)) {
    if (metaops_tcp_enabled()) return metaops_impl_cudaMemsetAsync((void *)(uintptr_t)ptr, value, size, stream);
    return cuda_memset_impl((void *)(uintptr_t)ptr, value, size);
}
METAOPS_API(CUresult, cuCtxDisablePeerAccess, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuCtxEnablePeerAccess, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuDeviceCanAccessPeer, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuDevicePrimaryCtxReset, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuEventCreate, 1, (void **event, unsigned flags), (event, flags)) {
    if (!event || (flags & ~7u) || ((flags & 4u) && !(flags & 2u)))
        return 1;
    int rc = metaops_impl_cudaEventCreateWithFlags((cudaEvent_t *)event, flags);
    return rc ? rc : (*event ? 0 : 2);
}
METAOPS_API(CUresult, cuEventDestroy_v2, 1, (void *event), (event)) {
    return event ? metaops_impl_cudaEventDestroy(event) : 400;
}
METAOPS_API(CUresult, cuEventElapsedTime, 1, (float *ms, void *start, void *end), (ms, start, end)) {
    return metaops_tcp_enabled() ? metaops_impl_cudaEventElapsedTime(ms, start, end) : 801;
}
METAOPS_API(CUresult, cuEventQuery, 1, (void *event), (event)) {
    return event ? metaops_impl_cudaEventQuery(event) : 400;
}
METAOPS_API(CUresult, cuEventRecord, 1, (void *event, void *stream), (event, stream)) {
    return event ? metaops_impl_cudaEventRecord(event, stream) : 400;
}
METAOPS_API(CUresult, cuEventSynchronize, 1, (void *event), (event)) {
    return event ? metaops_impl_cudaEventSynchronize(event) : 400;
}
METAOPS_API(CUresult, cuGraphDestroy, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuGraphExecDestroy, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuGraphExecKernelNodeSetParams, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuGraphGetNodes, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuGraphInstantiate, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuGraphKernelNodeGetParams, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuGraphLaunch, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuGraphNodeGetType, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuLinkAddData_v2, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuLinkAddFile_v2, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuLinkComplete, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuLinkCreate_v2, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuLinkDestroy, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuMemPrefetchAsync, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuMemcpy, 1, (CUdeviceptr dst, CUdeviceptr src, size_t bytes),
            (dst, src, bytes)) {
    if (!metaops_tcp_enabled()) return 801;
    return metaops_impl_cudaMemcpy((void *)(uintptr_t)dst, (void *)(uintptr_t)src, bytes, 4);
}
METAOPS_API(CUresult, cuMemcpy2DAsync_v2, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuMemcpyAsync, 1, (CUdeviceptr dst, CUdeviceptr src, size_t bytes, void *stream),
            (dst, src, bytes, stream)) {
    if (!metaops_tcp_enabled()) return 801;
    return metaops_impl_cudaMemcpyAsync((void *)(uintptr_t)dst, (void *)(uintptr_t)src, bytes, 4, stream);
}
METAOPS_API(CUresult, cuMemcpyHtoDAsync_v2, 1, (CUdeviceptr dst, const void *src, size_t bytes, void *stream),
            (dst, src, bytes, stream)) {
    return metaops_impl_cudaMemcpyAsync((void *)(uintptr_t)dst, src, bytes, 1, stream);
}
METAOPS_API(CUresult, cuMemcpyDtoHAsync_v2, 1, (void *dst, CUdeviceptr src, size_t bytes, void *stream),
            (dst, src, bytes, stream)) {
    return metaops_impl_cudaMemcpyAsync(dst, (const void *)(uintptr_t)src, bytes, 2, stream);
}
METAOPS_API(CUresult, cuMemcpyDtoDAsync_v2, 1, (CUdeviceptr dst, CUdeviceptr src, size_t bytes, void *stream),
            (dst, src, bytes, stream)) {
    if (!metaops_tcp_enabled()) return 801;
    return metaops_impl_cudaMemcpyAsync((void *)(uintptr_t)dst, (void *)(uintptr_t)src, bytes, 3, stream);
}
METAOPS_API(CUresult, cuMemcpyDtoH_v2, 1, (void *dst, CUdeviceptr src, size_t bytes), (dst, src, bytes)) {
    return metaops_impl_cudaMemcpy(dst, (const void *)(uintptr_t)src, bytes, 2);
}
METAOPS_API(CUresult, cuMemcpyHtoD_v2, 1, (CUdeviceptr dst, const void *src, size_t bytes),
            (dst, src, bytes)) {
    return metaops_impl_cudaMemcpy((void *)(uintptr_t)dst, src, bytes, 1);
}
METAOPS_API(CUresult, cuMemsetD8_v2, 1, (CUdeviceptr ptr, unsigned char value, size_t size),
            (ptr, value, size)) {
    if (!metaops_tcp_enabled()) return 801;
    return metaops_impl_cudaMemset((void *)(uintptr_t)ptr, value, size);
}
METAOPS_API(CUresult, cuModuleGetGlobal_v2, 1,
            (CUdeviceptr * out, size_t *bytes, void *module, const char *name), (out, bytes, module, name)) {
    return vendor_global(out, bytes, module, name);
}
METAOPS_API(CUresult, cuModuleLoadFatBinary, 1, (void **module, const void *image), (module, image)) {
    return metaops_impl_cuModuleLoadData(module, image);
}
METAOPS_API(CUresult, cuPointerGetAttributes, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuStreamBatchMemOp, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuStreamBeginCapture_v2, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuStreamCreate, 1, (void **stream, unsigned flags), (stream, flags)) {
    if (!stream || (flags & ~1u))
        return 1;
    int rc = metaops_impl_cudaStreamCreateWithFlags(stream, flags);
    return rc ? rc : (*stream ? 0 : 2);
}
METAOPS_API(CUresult, cuStreamDestroy_v2, 1, (void *stream), (stream)) {
    return metaops_impl_cudaStreamDestroy(stream);
}
METAOPS_API(CUresult, cuStreamEndCapture, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuStreamGetCaptureInfo_v2, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuStreamIsCapturing, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuStreamQuery, 1, (void *stream), (stream)) {
    return metaops_impl_cudaStreamQuery(stream);
}
METAOPS_API(CUresult, cuStreamSynchronize, 1, (void *stream), (stream)) {
    return metaops_impl_cudaStreamSynchronize(stream);
}
METAOPS_API(CUresult, cuStreamWaitEvent, 1, (void *stream, void *event, unsigned flags),
            (stream, event, flags)) {
    if (flags)
        return 1; /* external-event graph flags require graph support */
    return event ? metaops_impl_cudaStreamWaitEvent(stream, event, flags) : 400;
}
METAOPS_API(CUresult, cuStreamWaitValue32, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuThreadExchangeStreamCaptureMode, 1, (void), ()) { return 801; }
METAOPS_API(CUresult, cuMemHostAlloc, 1, (void **out, size_t bytes, unsigned flags), (out, bytes, flags)) {
    if (!bytes || (flags & ~7u))
        return 1;
    return metaops_impl_cudaHostAlloc(out, bytes, flags);
}
METAOPS_API(CUresult, cuMemFreeHost, 1, (void *ptr), (ptr)) {
    pthread_mutex_lock(&g_state_mu);
    VAlloc *allocation = find_alloc_containing_locked(ptr);
    int valid = allocation && allocation->is_host && allocation->ptr == ptr;
    pthread_mutex_unlock(&g_state_mu);
    return valid ? metaops_impl_cudaFreeHost(ptr) : 1;
}
METAOPS_API(CUresult, cuMemHostGetDevicePointer_v2, 1, (CUdeviceptr * out, void *ptr, unsigned flags),
            (out, ptr, flags)) {
    if (!out || !ptr || flags)
        return 1;
    if (!has_host_alias(ptr))
        return 1;
    *out = (uintptr_t)ptr;
    return 0;
}
static void *vendor_driver_symbol(const char *name) {
    if (!strcmp(name, "cuMemHostAlloc"))
        return (void *)cuMemHostAlloc;
    if (!strcmp(name, "cuMemFreeHost"))
        return (void *)cuMemFreeHost;
    if (!strcmp(name, "cuMemHostGetDevicePointer"))
        return (void *)cuMemHostGetDevicePointer_v2;
    if (!strcmp(name, "cuStreamDestroy"))
        return (void *)cuStreamDestroy_v2;
    if (!strcmp(name, "cuEventDestroy"))
        return (void *)cuEventDestroy_v2;
    if (!strcmp(name, "cuMemcpyHtoD"))
        return (void *)cuMemcpyHtoD_v2;
    if (!strcmp(name, "cuMemcpyDtoH"))
        return (void *)cuMemcpyDtoH_v2;
    if (!strcmp(name, "cuCtxPopCurrent"))
        return (void *)cuCtxPopCurrent;
    if (!strcmp(name, "cuCtxPopCurrent_v2"))
        return (void *)cuCtxPopCurrent_v2;
    if (!strcmp(name, "cuCtxPushCurrent"))
        return (void *)cuCtxPushCurrent;
    if (!strcmp(name, "cuCtxPushCurrent_v2"))
        return (void *)cuCtxPushCurrent_v2;
    if (!strcmp(name, "cuKernelGetAttribute"))
        return (void *)cuKernelGetAttribute;
    if (!strcmp(name, "cuKernelGetFunction"))
        return (void *)cuKernelGetFunction;
    if (!strcmp(name, "cuKernelGetLibrary"))
        return (void *)cuKernelGetLibrary;
    if (!strcmp(name, "cuKernelSetAttribute"))
        return (void *)cuKernelSetAttribute;
    if (!strcmp(name, "cuLibraryGetKernel"))
        return (void *)cuLibraryGetKernel;
    if (!strcmp(name, "cuLibraryLoadData"))
        return (void *)cuLibraryLoadData;
    if (!strcmp(name, "cuLibraryUnload"))
        return (void *)cuLibraryUnload;
    if (!strcmp(name, "cuCtxDisablePeerAccess"))
        return (void *)cuCtxDisablePeerAccess;
    if (!strcmp(name, "cuCtxEnablePeerAccess"))
        return (void *)cuCtxEnablePeerAccess;
    if (!strcmp(name, "cuDeviceCanAccessPeer"))
        return (void *)cuDeviceCanAccessPeer;
    if (!strcmp(name, "cuDevicePrimaryCtxReset"))
        return (void *)cuDevicePrimaryCtxReset;
    if (!strcmp(name, "cuEventCreate"))
        return (void *)cuEventCreate;
    if (!strcmp(name, "cuEventDestroy_v2"))
        return (void *)cuEventDestroy_v2;
    if (!strcmp(name, "cuEventElapsedTime"))
        return (void *)cuEventElapsedTime;
    if (!strcmp(name, "cuEventQuery"))
        return (void *)cuEventQuery;
    if (!strcmp(name, "cuEventRecord"))
        return (void *)cuEventRecord;
    if (!strcmp(name, "cuEventSynchronize"))
        return (void *)cuEventSynchronize;
    if (!strcmp(name, "cuGraphDestroy"))
        return (void *)cuGraphDestroy;
    if (!strcmp(name, "cuGraphExecDestroy"))
        return (void *)cuGraphExecDestroy;
    if (!strcmp(name, "cuGraphExecKernelNodeSetParams"))
        return (void *)cuGraphExecKernelNodeSetParams;
    if (!strcmp(name, "cuGraphGetNodes"))
        return (void *)cuGraphGetNodes;
    if (!strcmp(name, "cuGraphInstantiate"))
        return (void *)cuGraphInstantiate;
    if (!strcmp(name, "cuGraphKernelNodeGetParams"))
        return (void *)cuGraphKernelNodeGetParams;
    if (!strcmp(name, "cuGraphLaunch"))
        return (void *)cuGraphLaunch;
    if (!strcmp(name, "cuGraphNodeGetType"))
        return (void *)cuGraphNodeGetType;
    if (!strcmp(name, "cuLinkAddData_v2"))
        return (void *)cuLinkAddData_v2;
    if (!strcmp(name, "cuLinkAddFile_v2"))
        return (void *)cuLinkAddFile_v2;
    if (!strcmp(name, "cuLinkComplete"))
        return (void *)cuLinkComplete;
    if (!strcmp(name, "cuLinkCreate_v2"))
        return (void *)cuLinkCreate_v2;
    if (!strcmp(name, "cuLinkDestroy"))
        return (void *)cuLinkDestroy;
    if (!strcmp(name, "cuMemPrefetchAsync"))
        return (void *)cuMemPrefetchAsync;
    if (!strcmp(name, "cuMemcpy"))
        return (void *)cuMemcpy;
    if (!strcmp(name, "cuMemcpy2DAsync_v2"))
        return (void *)cuMemcpy2DAsync_v2;
    if (!strcmp(name, "cuMemcpyAsync"))
        return (void *)cuMemcpyAsync;
    if (!strcmp(name, "cuMemcpyHtoDAsync") || !strcmp(name, "cuMemcpyHtoDAsync_v2"))
        return (void *)cuMemcpyHtoDAsync_v2;
    if (!strcmp(name, "cuMemcpyDtoHAsync") || !strcmp(name, "cuMemcpyDtoHAsync_v2"))
        return (void *)cuMemcpyDtoHAsync_v2;
    if (!strcmp(name, "cuMemcpyDtoDAsync") || !strcmp(name, "cuMemcpyDtoDAsync_v2"))
        return (void *)cuMemcpyDtoDAsync_v2;
    if (!strcmp(name, "cuMemcpyDtoH_v2"))
        return (void *)cuMemcpyDtoH_v2;
    if (!strcmp(name, "cuMemcpyHtoD_v2"))
        return (void *)cuMemcpyHtoD_v2;
    if (!strcmp(name, "cuMemsetD8_v2"))
        return (void *)cuMemsetD8_v2;
    if (!strcmp(name, "cuModuleGetGlobal_v2"))
        return (void *)cuModuleGetGlobal_v2;
    if (!strcmp(name, "cuModuleLoadFatBinary"))
        return (void *)cuModuleLoadFatBinary;
    if (!strcmp(name, "cuPointerGetAttributes"))
        return (void *)cuPointerGetAttributes;
    if (!strcmp(name, "cuStreamBatchMemOp"))
        return (void *)cuStreamBatchMemOp;
    if (!strcmp(name, "cuStreamBeginCapture_v2"))
        return (void *)cuStreamBeginCapture_v2;
    if (!strcmp(name, "cuStreamCreate"))
        return (void *)cuStreamCreate;
    if (!strcmp(name, "cuStreamDestroy_v2"))
        return (void *)cuStreamDestroy_v2;
    if (!strcmp(name, "cuStreamEndCapture"))
        return (void *)cuStreamEndCapture;
    if (!strcmp(name, "cuStreamGetCaptureInfo_v2"))
        return (void *)cuStreamGetCaptureInfo_v2;
    if (!strcmp(name, "cuStreamIsCapturing"))
        return (void *)cuStreamIsCapturing;
    if (!strcmp(name, "cuStreamQuery")) return (void *)cuStreamQuery;
    if (!strcmp(name, "cuStreamSynchronize"))
        return (void *)cuStreamSynchronize;
    if (!strcmp(name, "cuStreamWaitEvent"))
        return (void *)cuStreamWaitEvent;
    if (!strcmp(name, "cuStreamWaitValue32"))
        return (void *)cuStreamWaitValue32;
    if (!strcmp(name, "cuThreadExchangeStreamCaptureMode"))
        return (void *)cuThreadExchangeStreamCaptureMode;
    if (!strcmp(name, "cuMemsetD8Async"))
        return (void *)cuMemsetD8Async;
    if (!strcmp(name, "cuModuleGetLoadingMode"))
        return (void *)vendor_loading_mode;
    if (!strcmp(name, "cuLibraryGetModule"))
        return (void *)vendor_library_module;
    if (!strcmp(name, "cuLibraryGetGlobal"))
        return (void *)vendor_global;
    if (!strcmp(name, "cuModuleGetGlobal"))
        return (void *)vendor_global;
    return NULL;
}
