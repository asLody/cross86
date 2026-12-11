// Darwin unix library for the ARM64EC frontend under Wine.
//
// Wine maps ARM64EC code (MEM_EXTENDED_PARAMETER_EC_CODE) with MAP_JIT. A
// MAP_JIT page is writable only on a thread that has disabled JIT write
// protection, and Wine's fault handler does not flip such pages, so every
// code heap write must run inside a begin/end pair on the writing thread.
//
// XNU also traps EL0 reads of CTR_EL0, so the cache-line-size query in the
// generic AArch64 cache maintenance sequence cannot run here.

#include <libkern/OSCacheControl.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

typedef int32_t NTSTATUS;
typedef NTSTATUS (*unixlib_entry_t)(void *);

#define STATUS_SUCCESS ((NTSTATUS)0)
#define STATUS_NOT_SUPPORTED ((NTSTATUS)0xC00000BB)

// Write windows can nest; only the outermost pair toggles the thread state.
static __thread unsigned int jit_write_depth;

static NTSTATUS jit_write_begin(void *args)
{
    (void)args;
    if (!pthread_jit_write_protect_supported_np()) return STATUS_NOT_SUPPORTED;
    if (jit_write_depth++ == 0) pthread_jit_write_protect_np(0);
    return STATUS_SUCCESS;
}

static NTSTATUS jit_write_end(void *args)
{
    (void)args;
    if (!pthread_jit_write_protect_supported_np()) return STATUS_NOT_SUPPORTED;
    if (jit_write_depth != 0 && --jit_write_depth == 0) pthread_jit_write_protect_np(1);
    return STATUS_SUCCESS;
}

// Layout must match `SyncInstructionCacheArgs` in src/ntdll.rs.
struct sync_icache_args
{
    uint64_t address;
    uint64_t size;
};

static NTSTATUS sync_icache(void *args)
{
    const struct sync_icache_args *params = args;
    sys_icache_invalidate((void *)(uintptr_t)params->address, (size_t)params->size);
    return STATUS_SUCCESS;
}

// Order must match UNIX_CALL_* in src/ntdll.rs.
__attribute__((visibility("default"), used))
const unixlib_entry_t __wine_unix_call_funcs[] = {
    jit_write_begin,
    jit_write_end,
    sync_icache,
};
