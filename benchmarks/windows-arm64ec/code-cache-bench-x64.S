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

.p2align 6
.globl code_cache_bench_small
code_cache_bench_small:
.rept 8192
    xor eax, eax
    .rept 4
        add rax, rcx
        xor rax, rdx
    .endr
    mov eax, 1
    ret
    .fill 32, 1, 0x90
.endr

.p2align 8
.globl code_cache_bench_medium
code_cache_bench_medium:
.rept 4096
    xor eax, eax
    .rept 8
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

.p2align 9
.globl code_cache_bench_pressure
code_cache_bench_pressure:
.rept 65536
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

.p2align 7
.globl code_cache_bench_branch
code_cache_bench_branch:
.rept 4096
    xor eax, eax
    test rcx, rcx
    jz 1f
    add rax, rcx
    xor rax, rdx
1:
    test rdx, rdx
    jnz 2f
    add rax, r8
    xor rax, r9
2:
    test r8, r8
    jz 3f
    rol rax, 11
3:
    mov eax, 1
    ret
    .fill 89, 1, 0x90
.endr

.p2align 6
.globl code_cache_bench_call
code_cache_bench_call:
.rept 4096
    call 1f
    mov eax, 1
    ret
1:
    xor eax, eax
    ret
    .fill 50, 1, 0x90
.endr

.p2align 6
.globl code_cache_bench_fault
code_cache_bench_fault:
.rept 256
    xor r10d, r10d
    mov rax, qword ptr [r10]
    .rept 20
        nop
    .endr
    mov eax, 1
    ret
    .fill 32, 1, 0x90
.endr

.p2align 6
.globl code_cache_bench_fault_store
code_cache_bench_fault_store:
.rept 256
    xor r10d, r10d
    mov qword ptr [r10], rax
    .rept 20
        nop
    .endr
    mov eax, 1
    ret
    .fill 32, 1, 0x90
.endr

.p2align 6
.globl code_cache_bench_fault_div
code_cache_bench_fault_div:
.rept 256
    xor edx, edx
    xor r10d, r10d
    mov eax, 1
    div r10
    .rept 20
        nop
    .endr
    mov eax, 1
    ret
    .fill 25, 1, 0x90
.endr

.p2align 6
.globl code_cache_bench_fault_call
code_cache_bench_fault_call:
.rept 256
    call 1f
    jmp 2f
1:
    ret
2:
    xor r10d, r10d
    mov rax, qword ptr [r10]
    .rept 20
        nop
    .endr
    mov eax, 1
    ret
    .fill 24, 1, 0x90
.endr

.section .rdata,"dr"
.p2align 3
code_cache_bench_data:
    .quad 0x123456789abcdef0

.section .drectve
.ascii " -export:code_cache_bench_tiny"
.ascii " -export:code_cache_bench_small"
.ascii " -export:code_cache_bench_medium"
.ascii " -export:code_cache_bench_heavy"
.ascii " -export:code_cache_bench_pressure"
.ascii " -export:code_cache_bench_memory"
.ascii " -export:code_cache_bench_branch"
.ascii " -export:code_cache_bench_call"
.ascii " -export:code_cache_bench_fault"
.ascii " -export:code_cache_bench_fault_store"
.ascii " -export:code_cache_bench_fault_div"
.ascii " -export:code_cache_bench_fault_call"
