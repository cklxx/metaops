#define _GNU_SOURCE
#include "metaops_call_log.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

/* Bounded, synchronous batching: no helper thread, no unbounded record array. */
static pthread_once_t once = PTHREAD_ONCE_INIT;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static char buffer[65536];
static size_t used;
static uint64_t sequence, written, dropped, buffered_calls, unresolved, thread_count;
static int fd = -1, opened, error_code, automatic_path;
static const char *path_template;
static __thread uint64_t thread_sequence, thread_instance;
static __thread pid_t tid;
static __thread const char *thread_role;

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ULL + t.tv_nsec;
}
static void failure(int error) {
    if (!error_code) fprintf(stderr, "[metaops call log] %s\n", strerror(error));
    error_code = error;
}
static void open_log(void) {
    if (opened || !path_template) return;
    opened = 1;
    char path[4096], pid[32];
    snprintf(pid, sizeof(pid), "%ld", (long)getpid());
    const char *rank = getenv("RANK");
    if (!rank || !*rank) rank = "0";
    size_t n = 0;
    for (const char *p = path_template; *p; ++p) {
        const char *v = p;
        size_t length = 1;
        if (*p == '%' && p[1] == 'p') { v = pid; length = strlen(v); ++p; }
        else if (*p == '%' && p[1] == 'r') { v = rank; length = strlen(v); ++p; }
        if (n + length >= sizeof(path)) { failure(ENAMETOOLONG); return; }
        memcpy(path + n, v, length); n += length;
    }
    path[n] = 0;
    /* Default names stay unique even when a PID is reused. Explicit paths still
     * refuse overwrite, so two runs cannot become one apparently valid log. */
    fd = automatic_path ? mkostemps(path, 6, O_CLOEXEC) :
        open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd < 0) { failure(errno); return; }
    if (automatic_path) fprintf(stderr, "[metaops call log] %s\n", path);
    used = (size_t)snprintf(buffer, sizeof(buffer),
        "{\"type\":\"header\",\"format\":\"metaops_cuda_calls\",\"schema_version\":1,"
        "\"source\":\"metaops_mock\",\"pid\":%ld,\"clock\":\"CLOCK_MONOTONIC\","
        "\"order\":\"api_entry\"}\n", (long)getpid());
}
static void flush_locked(void) {
    if (!used) return;
    size_t offset = 0;
    while (fd >= 0 && !error_code && offset < used) {
        ssize_t n = write(fd, buffer + offset, used - offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { failure(n < 0 ? errno : EIO); break; }
        offset += (size_t)n;
    }
    if (offset == used) written += buffered_calls;
    else dropped += buffered_calls;
    used = 0; buffered_calls = 0;
}
static void fork_prepare(void) { pthread_mutex_lock(&mu); flush_locked(); }
static void fork_parent(void) { pthread_mutex_unlock(&mu); }
static void fork_child(void) {
    if (fd >= 0) close(fd);
    fd = -1; opened = error_code = 0; used = 0;
    sequence = written = dropped = buffered_calls = unresolved = thread_count = 0;
    thread_sequence = thread_instance = 0; tid = 0; thread_role = NULL;
    pthread_mutex_unlock(&mu);
}
static void initialize(void) {
    const char *p = getenv("METAOPS_CUDA_CALL_LOG");
    automatic_path = !p || !*p;
    path_template = automatic_path ? "metaops-cuda-calls-%r-%p-XXXXXX.jsonl" : strdup(p);
    if (!path_template) failure(ENOMEM);
    pthread_atfork(fork_prepare, fork_parent, fork_child);
}
__attribute__((constructor)) static void start(void) { pthread_once(&once, initialize); }

void metaops_call_log_enter(const char *name, int domain) {
    int saved_errno = errno;
    pthread_once(&once, initialize);
    if (!path_template) { errno = saved_errno; return; }
    pthread_mutex_lock(&mu);
    open_log();
    if (!tid) {
        tid = (pid_t)syscall(SYS_gettid);
        thread_instance = ++thread_count;
    }
    ++sequence; ++thread_sequence;
    if (error_code) { ++dropped; pthread_mutex_unlock(&mu); errno = saved_errno; return; }
    const char *role = thread_role ? thread_role : (tid == getpid() ? "main" : "other");
    char line[768];
    int n = snprintf(line, sizeof(line),
        "{\"type\":\"call\",\"name\":\"%s:%s\",\"pid\":%ld,\"tid\":%ld,"
        "\"thread_instance\":%" PRIu64 ",\"thread_sequence\":%" PRIu64 ","
        "\"sequence\":%" PRIu64 ",\"role\":\"%s\",\"start_ns\":%" PRIu64 "}\n",
        domain == 1 ? "cuda_driver" : "cuda_runtime", name, (long)getpid(), (long)tid,
        thread_instance, thread_sequence, sequence, role, now_ns());
    if (n < 0 || (size_t)n >= sizeof(line)) { ++dropped; failure(EOVERFLOW); }
    else {
        if (used + (size_t)n > sizeof(buffer)) flush_locked();
        if (error_code) ++dropped;
        else { memcpy(buffer + used, line, (size_t)n); used += (size_t)n; ++buffered_calls; }
    }
    pthread_mutex_unlock(&mu);
    errno = saved_errno;
}
void metaops_call_log_unresolved_driver_symbol(void) {
    pthread_once(&once, initialize);
    if (!path_template) return;
    pthread_mutex_lock(&mu); ++unresolved; pthread_mutex_unlock(&mu);
}
int metaops_cuda_call_log_flush(void) {
    pthread_once(&once, initialize);
    pthread_mutex_lock(&mu); open_log(); flush_locked();
    int result = error_code;
    pthread_mutex_unlock(&mu); return result;
}
int metaops_cuda_call_log_set_thread_role(const char *role) {
    if (!role) return EINVAL;
    const char *value = !strcmp(role, "main") ? "main" :
        !strcmp(role, "execute") ? "execute" : !strcmp(role, "other") ? "other" : NULL;
    if (!value || (!strcmp(value, "main") && syscall(SYS_gettid) != getpid())) return EINVAL;
    thread_role = value;
    return 0;
}
__attribute__((destructor)) static void finish(void) {
    pthread_once(&once, initialize);
    if (!path_template) return;
    pthread_mutex_lock(&mu);
    open_log(); flush_locked();
    if (fd >= 0 && !error_code) {
        used = (size_t)snprintf(buffer, sizeof(buffer),
            "{\"type\":\"summary\",\"pid\":%ld,\"calls\":%" PRIu64 ","
            "\"written\":%" PRIu64 ",\"dropped\":%" PRIu64 ",\"io_error\":%d,"
            "\"unresolved_driver_symbols\":%" PRIu64 "}\n",
            (long)getpid(), sequence, written, dropped, error_code, unresolved);
        flush_locked();
    }
    if (fd >= 0) close(fd);
    fd = -1;
    pthread_mutex_unlock(&mu);
}
