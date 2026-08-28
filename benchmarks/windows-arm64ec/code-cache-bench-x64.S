.intel_syntax noprefix
.text

.p2align 4
.globl code_cache_bench_tiny
code_cache_bench_tiny:
.rept 32768
    mov eax, 1
    ret
    .fill 10, 1, 0x90
.endr

.p2align 9
.globl code_cache_bench_heavy
code_cache_bench_heavy:
.rept 4096
    xor eax, eax
    .rept 24
        add rax, rcx
        xor rax, rdx
        add rax, r8
        xor rax, r9
        rol rax, 7
    .endr
    mov eax, 1
    ret
    .fill 120, 1, 0x90
.endr

.p2align 6
.globl code_cache_bench_memory
code_cache_bench_memory:
.rept 8192
    lea rax, [rip + code_cache_bench_data]
    mov rax, [rax]
    add rax, rcx
    xor rax, rdx
    rol rax, 13
    mov eax, 1
    ret
    .fill 38, 1, 0x90
.endr

.section .rdata,"dr"
.p2align 3
code_cache_bench_data:
    .quad 0x123456789abcdef0

.section .drectve
.ascii " -export:code_cache_bench_tiny"
.ascii " -export:code_cache_bench_heavy"
.ascii " -export:code_cache_bench_memory"
