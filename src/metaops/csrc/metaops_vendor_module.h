/* Read executable resource metadata; no operation dimensions or vendor algorithm IDs. */
#include <elf.h>
#include <stdatomic.h>

typedef struct VendorImage {
    const unsigned char *data;
    size_t size;
    int owned;
    struct VendorImage *next;
} VendorImage;
typedef struct VendorGlobal {
    char *name;
    void *address;
    size_t size;
    struct VendorGlobal *next;
} VendorGlobal;
typedef struct VendorFunction VendorFunction;
typedef struct {
    VendorImage *images;
    VendorGlobal *globals;
    VendorFunction *functions;
    pthread_mutex_t mutex;
} VendorModule;
struct VendorFunction {
    VendorModule *module;
    char *name;
    int regs, shared, maxthreads, binary, cache_ca;
    atomic_int dynamic_limit, carveout;
    VendorFunction *next;
};

static void vendor_unload_image(VendorModule *module) {
    if (!module)
        return;
    VendorFunction *f = module->functions;
    while (f) {
        VendorFunction *next = f->next;
        free(f->name);
        free(f);
        f = next;
    }
    VendorGlobal *g = module->globals;
    while (g) {
        VendorGlobal *next = g->next;
        vmem_free(g->address);
        free(g->name);
        free(g);
        g = next;
    }
    VendorImage *im = module->images;
    while (im) {
        VendorImage *next = im->next;
        if (im->owned)
            free((void *)im->data);
        free(im);
        im = next;
    }
    pthread_mutex_destroy(&module->mutex);
    free(module);
}

static const Elf64_Shdr *vendor_sections(const unsigned char *base) {
    const Elf64_Ehdr *h = (const void *)base;
    return (const void *)(base + h->e_shoff);
}
static int vendor_add_elf(VendorModule *module, const unsigned char *base, size_t size, int owned) {
    if (size && size < sizeof(Elf64_Ehdr))
        return 209;
    const Elf64_Ehdr *h = (const void *)base;
    if (memcmp(base, ELFMAG, SELFMAG) || h->e_ident[EI_CLASS] != ELFCLASS64 ||
        h->e_ident[EI_DATA] != ELFDATA2LSB || h->e_machine != 190 || h->e_shentsize != sizeof(Elf64_Shdr) ||
        h->e_shnum == 0)
        return 209;
    if (!size) {
        if (h->e_shoff > SIZE_MAX - (size_t)h->e_shnum * sizeof(Elf64_Shdr))
            return 209;
        size = h->e_shoff + (size_t)h->e_shnum * sizeof(Elf64_Shdr);
        const Elf64_Shdr *sections = vendor_sections(base);
        for (unsigned i = 0; i < h->e_shnum; ++i) {
            if (sections[i].sh_type == SHT_NOBITS)
                continue;
            if (sections[i].sh_offset > SIZE_MAX - sections[i].sh_size)
                return 209;
            size_t end = sections[i].sh_offset + sections[i].sh_size;
            if (end > size)
                size = end;
        }
    }
    if (h->e_shoff > size || h->e_shnum > (size - h->e_shoff) / sizeof(Elf64_Shdr))
        return 209;
    const Elf64_Shdr *sections = vendor_sections(base);
    for (unsigned i = 0; i < h->e_shnum; ++i) {
        const Elf64_Shdr *sec = &sections[i];
        if (sec->sh_type != SHT_NOBITS && (sec->sh_offset > size || sec->sh_size > size - sec->sh_offset))
            return 209;
    }
    VendorImage *image = calloc(1, sizeof(*image));
    if (!image)
        return 2;
    if (!owned) {
        unsigned char *copy = malloc(size);
        if (!copy) {
            free(image);
            return 2;
        }
        memcpy(copy, base, size);
        base = copy;
    }
    *image = (VendorImage){base, size, 1, module->images};
    module->images = image;
    return 0;
}
static int vendor_load_image(void **out, const void *input) {
    if (!out || !input)
        return 1;
    *out = NULL;
    const unsigned char *base = input;
    uint32_t magic;
    memcpy(&magic, base, 4);
    VendorModule *module = calloc(1, sizeof(*module));
    if (!module)
        return 2;
    pthread_mutex_init(&module->mutex, NULL);
    if (magic == 0x464c457f) {
        int rc = vendor_add_elf(module, base, 0, 0);
        if (rc) {
            vendor_unload_image(module);
            return rc;
        }
        *out = module;
        return 0;
    }
    if (magic == 0x466243b1) {
        memcpy(&base, base + 8, sizeof(base));
        memcpy(&magic, base, 4);
    }

    if (magic != 0xba55ed50) {
        vendor_unload_image(module);
        return 209;
    }
    uint16_t header;
    uint64_t bytes;
    memcpy(&header, base + 6, 2);
    memcpy(&bytes, base + 8, 8);
    if (header < 16 || bytes > (1ULL << 32)) {
        vendor_unload_image(module);
        return 209;
    }
    const unsigned char *cursor = base + header, *end = cursor + bytes;
    unsigned target = g_hw.major * 10 + g_hw.minor, best = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (cursor = base + header; cursor + 64 <= end;) {
            uint16_t kind;
            uint32_t hs, ps, cs, arch;
            uint64_t flags, usize;
            memcpy(&kind, cursor, 2);
            memcpy(&hs, cursor + 4, 4);
            memcpy(&ps, cursor + 8, 4);
            memcpy(&cs, cursor + 16, 4);
            memcpy(&arch, cursor + 28, 4);
            memcpy(&flags, cursor + 40, 8);
            memcpy(&usize, cursor + 56, 8);
            size_t payload = ps > cs ? ps : cs;
            if (hs < 64 || hs > (size_t)(end - cursor) || payload > (size_t)(end - cursor) - hs) {
                vendor_unload_image(module);
                return 209;
            }

            if (kind == 2 && arch <= target && arch / 10 == target / 10) {
                if (!pass) {
                    if (arch > best)
                        best = arch;
                } else if (arch == best) {
                    const unsigned char *data = cursor + hs;
                    unsigned char *expanded = NULL;
                    size_t n = payload;
                    if (flags & (0x1000 | 0x2000 | 0x8000)) {
                        if (!usize || usize > 64 * 1024 * 1024) {
                            vendor_unload_image(module);
                            return 801;
                        }
                        expanded = malloc(usize);
                        if (!expanded) {
                            vendor_unload_image(module);
                            return 2;
                        }
                        int rc = -1;
                        void *lib = NULL;
                        if (flags & 0x2000) {
                            lib = dlopen("liblz4.so.1", RTLD_NOW | RTLD_LOCAL);
                            int (*unpack)(const char *, char *, int, int) =
                                lib ? metaops_real_dlsym(lib, "LZ4_decompress_safe") : NULL;
                            if (unpack)
                                rc = unpack((const char *)data, (char *)expanded, cs, usize);
                        } else if (flags & 0x8000) {
                            lib = dlopen("libzstd.so.1", RTLD_NOW | RTLD_LOCAL);
                            size_t (*unpack)(void *, size_t, const void *, size_t) =
                                lib ? metaops_real_dlsym(lib, "ZSTD_decompress") : NULL;
                            if (unpack) {
                                size_t got = unpack(expanded, usize, data, cs);
                                if (got <= usize)
                                    rc = (int)got;
                            }
                        } else {
                            lib = dlopen("libz.so.1", RTLD_NOW | RTLD_LOCAL);
                            int (*unpack)(void *, unsigned long *, const void *, unsigned long) =
                                lib ? metaops_real_dlsym(lib, "uncompress") : NULL;
                            unsigned long got = usize;
                            if (unpack && unpack(expanded, &got, data, payload) == 0)
                                rc = got;
                        }
                        if (lib)
                            dlclose(lib);
                        if (rc < 0 || (uint64_t)rc != usize) {
                            free(expanded);
                            vendor_unload_image(module);
                            return 801;
                        }
                        data = expanded;
                        n = rc;
                    }
                    int rc = vendor_add_elf(module, data, n, expanded != NULL);
                    if (rc) {
                        free(expanded);
                        vendor_unload_image(module);
                        return rc;
                    }
                }
            }
            cursor += hs + payload;
        }
    }
    /* Runtime registers fatbins for multiple architectures before knowing which
     * functions will be used. Keep an empty lazy registration; function lookup
     * still fails if no executable image exists for this virtual device. */
    *out = module;
    return 0;
}
/* Own the file image and validate its bounded extent before parsing. */
static int vendor_load_file(void **out, const char *path) {
    if (!out || !path)
        return 1;
    *out = NULL;
    FILE *file = fopen(path, "rb");
    if (!file)
        return 301;
    struct stat st;
    if (fstat(fileno(file), &st) || st.st_size < 64 || st.st_size > (1LL << 30)) {
        fclose(file);
        return 209;
    }
    size_t size = st.st_size;
    unsigned char *data = malloc(size);
    if (!data) {
        fclose(file);
        return 2;
    }
    int ok = fread(data, 1, size, file) == size;
    fclose(file);
    if (!ok) {
        free(data);
        return 304;
    }
    VendorModule *module = calloc(1, sizeof(*module));
    if (!module) {
        free(data);
        return 2;
    }
    pthread_mutex_init(&module->mutex, NULL);
    int rc = vendor_add_elf(module, data, size, 1);
    if (rc) {
        free(data);
        vendor_unload_image(module);
        return rc;
    }
    *out = module;
    return 0;
}
static int vendor_get_function(void **out, void *mod, const char *name) {
    if (!out || !mod || !name)
        return 1;
    VendorModule *module = mod;
    pthread_mutex_lock(&module->mutex);
    for (VendorFunction *fn = module->functions; fn; fn = fn->next) {
        if (!strcmp(fn->name, name)) {
            *out = fn;
            pthread_mutex_unlock(&module->mutex);
            return 0;
        }
    }
    for (VendorImage *image = module->images; image; image = image->next) {
        const Elf64_Ehdr *h = (const void *)image->data;
        const Elf64_Shdr *sections = vendor_sections(image->data);
        if (h->e_shstrndx >= h->e_shnum)
            continue;
        const Elf64_Shdr *strings = &sections[h->e_shstrndx];
        if (strings->sh_offset > image->size || strings->sh_size > image->size - strings->sh_offset)
            continue;
        const char *names = (const void *)(image->data + strings->sh_offset);
        int regs = -1, shared = 0, maxthreads = 1024, cache_ca = 0;
        for (unsigned i = 0; i < h->e_shnum; ++i) {
            const Elf64_Shdr *sec = &sections[i];
            if (sec->sh_name >= strings->sh_size)
                continue;
            const char *s = names + sec->sh_name;
            if (!memchr(s, 0, strings->sh_size - sec->sh_name))
                continue;
            if (!strncmp(s, ".text.", 6) && !strcmp(s + 6, name))
                regs = sec->sh_info >> 24;
            if (!strncmp(s, ".nv.shared.", 11) && !strcmp(s + 11, name))
                shared = sec->sh_size;
            if (!strncmp(s, ".nv.info.", 9) && !strcmp(s + 9, name) && sec->sh_offset <= image->size &&
                sec->sh_size <= image->size - sec->sh_offset) {
                const unsigned char *p = image->data + sec->sh_offset, *end = p + sec->sh_size;
                while (p + 4 <= end) {
                    unsigned format = p[0], attr = p[1];
                    if (attr == 0x21 && format == 1)
                        cache_ca = 1;
                    uint16_t len;
                    memcpy(&len, p + 2, 2);
                    if (format == 4) {
                        if (p + 4 + len > end)
                            break;
                        if (attr == 5 && len == 12) {
                            unsigned dims[3];
                            memcpy(dims, p + 4, 12);
                            uint64_t product = (uint64_t)dims[0] * dims[1];
                            if (!product || !dims[2] || product > 1024 || product * dims[2] > 1024) {
                                pthread_mutex_unlock(&module->mutex);
                                return 209;
                            }
                            maxthreads = product * dims[2];
                        }
                        p += 4 + len;
                    } else
                        p += 4;
                }
            }
        }
        if (regs >= 0) {
            VendorFunction *fn = calloc(1, sizeof(*fn));
            if (!fn) {
                pthread_mutex_unlock(&module->mutex);
                return 2;
            }
            fn->name = strdup(name);
            if (!fn->name) {
                free(fn);
                pthread_mutex_unlock(&module->mutex);
                return 2;
            }
            fn->module = module;
            fn->regs = regs;
            fn->shared = shared;
            fn->maxthreads = maxthreads;
            fn->binary = h->e_flags & 255;
            fn->cache_ca = cache_ca;
            fn->carveout = -1; /* CU_SHAREDMEM_CARVEOUT_DEFAULT */
            int default_dynamic = query_device_attr(8, t_current_device) - shared;
            fn->dynamic_limit = default_dynamic > 0 ? default_dynamic : 0;
            fn->next = module->functions;
            module->functions = fn;
            register_kernel_name(fn, name);
            *out = fn;
            pthread_mutex_unlock(&module->mutex);
            return 0;
        }
    }
    pthread_mutex_unlock(&module->mutex);
    return 500;
}

static int vendor_global_address(uint64_t *out, size_t *bytes, void *handle, const char *name) {
    if (!out || !handle || !name)
        return 1;
    VendorModule *module = handle;
    pthread_mutex_lock(&module->mutex);
    for (VendorGlobal *g = module->globals; g; g = g->next) {
        if (!strcmp(name, g->name)) {
            *out = (uintptr_t)g->address;
            if (bytes)
                *bytes = g->size;
            pthread_mutex_unlock(&module->mutex);
            return 0;
        }
    }
    for (VendorImage *im = module->images; im; im = im->next) {
        const Elf64_Ehdr *h = (const void *)im->data;
        const Elf64_Shdr *sections = vendor_sections(im->data);
        for (unsigned i = 0; i < h->e_shnum; ++i) {
            const Elf64_Shdr *sec = &sections[i];
            if (sec->sh_type != SHT_SYMTAB || sec->sh_link >= h->e_shnum ||
                sec->sh_entsize != sizeof(Elf64_Sym) || sec->sh_offset > im->size ||
                sec->sh_size > im->size - sec->sh_offset)
                continue;
            const Elf64_Shdr *strings = &sections[sec->sh_link];
            if (strings->sh_offset > im->size || strings->sh_size > im->size - strings->sh_offset)
                continue;
            const char *names = (const void *)(im->data + strings->sh_offset);
            const Elf64_Sym *symbols = (const void *)(im->data + sec->sh_offset);
            for (size_t j = 0; j < sec->sh_size / sizeof(*symbols); ++j) {
                const Elf64_Sym *sym = &symbols[j];
                if (ELF64_ST_TYPE(sym->st_info) != STT_OBJECT || sym->st_name >= strings->sh_size ||
                    sym->st_shndx >= h->e_shnum || !sym->st_size)
                    continue;
                const char *n = names + sym->st_name;
                if (!memchr(n, 0, strings->sh_size - sym->st_name) || strcmp(n, name))
                    continue;
                const Elf64_Shdr *data = &sections[sym->st_shndx];
                if (sym->st_value > data->sh_size || sym->st_size > data->sh_size - sym->st_value) {
                    pthread_mutex_unlock(&module->mutex);
                    return 209;
                }
                VendorGlobal *g = calloc(1, sizeof(*g));
                if (!g) {
                    pthread_mutex_unlock(&module->mutex);
                    return 2;
                }
                g->address = vmem_alloc(sym->st_size, 0);
                g->name = strdup(name);
                g->size = sym->st_size;
                if (!g->address || !g->name) {
                    vmem_free(g->address);
                    free(g->name);
                    free(g);
                    pthread_mutex_unlock(&module->mutex);
                    return 2;
                }
                if (data->sh_type != SHT_NOBITS && data->sh_offset <= im->size &&
                    sym->st_value <= im->size - data->sh_offset &&
                    sym->st_size <= im->size - data->sh_offset - sym->st_value)
                    memcpy(g->address, im->data + data->sh_offset + sym->st_value, sym->st_size);
                g->next = module->globals;
                module->globals = g;
                *out = (uintptr_t)g->address;
                if (bytes)
                    *bytes = g->size;
                pthread_mutex_unlock(&module->mutex);
                return 0;
            }
        }
    }
    pthread_mutex_unlock(&module->mutex);
    return 500;
}
static int vendor_function_attr(int *out, int attr, void *func) {
    if (!out || !func)
        return 1;
    VendorFunction *f = func;
    switch (attr) {
    case 0:
        *out = f->maxthreads;
        break;
    case 1:
        *out = f->shared;
        break;
    case 2:
    case 3:
        *out = 0;
        break;
    case 4:
        *out = f->regs;
        break;
    case 5:
    case 6:
        *out = f->binary;
        break;
    case 7:
        *out = f->cache_ca;
        break;
    case 8:
        *out = f->dynamic_limit;
        break;
    case 9:
        *out = f->carveout;
        break;
    case 10:
    case 11:
    case 12:
    case 13:
    case 14:
    case 15:
        /* The supported SM 8.x architecture has no thread-block clusters. */
        if (f->binary >= 90)
            return 801;
        *out = 0;
        break;
    default:
        return 1; /* CUDA_ERROR_INVALID_VALUE for an unknown attribute enum. */
    }
    return 0;
}

static int vendor_function_set(void *func, int attr, int value) {
    if (!func)
        return 1;
    VendorFunction *f = func;
    if (attr == 8) {
        if (value < 0 || value > query_device_attr(97, t_current_device) - f->shared)
            return 1;
        f->dynamic_limit = value;
        return 0;
    }
    if (attr == 9) {
        if (value < -1 || value > 100)
            return 1;
        f->carveout = value;
        return 0; /* preferred shared memory carveout hint */
    }
    return 801;
}
static int vendor_occupancy(int *out, void *func, int threads, size_t dynamic) {
    if (!out || !func || threads <= 0)
        return 1;
    VendorFunction *f = func;
    if (threads > f->maxthreads || threads > query_device_attr(1, t_current_device) ||
        dynamic > (size_t)query_device_attr(97, t_current_device) ||
        (size_t)f->shared > (size_t)query_device_attr(97, t_current_device) - dynamic) {
        *out = 0;
        return 0;
    }
    int n = query_device_attr(106, t_current_device), warps = (threads + 31) / 32;
    int bythreads = query_device_attr(39, t_current_device) / (warps * 32);
    if (n > bythreads)
        n = bythreads;
    int regs = ((f->regs * 32 + 255) / 256) * 256;
    if (regs) {
        int r = query_device_attr(82, t_current_device) / (regs * warps);
        if (n > r)
            n = r;
    }
    size_t smem = dynamic + f->shared + query_device_attr(111, t_current_device);
    smem = (smem + 255) & ~(size_t)255;
    if (smem) {
        int r = query_device_attr(81, t_current_device) / smem;
        if (n > r)
            n = r;
    }
    if (threads > f->maxthreads || threads > query_device_attr(1, t_current_device) ||
        dynamic + (size_t)f->shared > (size_t)query_device_attr(97, t_current_device))
        n = 0;
    *out = n;
    return 0;
}
