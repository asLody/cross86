.intel_syntax noprefix
.text

.p2align 4
.globl code_cache_bench_targets
code_cache_bench_targets:
.rept 32768
    mov eax, 1
    ret
    .fill 10, 1, 0x90
.endr

.section .drectve
.ascii " -export:code_cache_bench_targets"
