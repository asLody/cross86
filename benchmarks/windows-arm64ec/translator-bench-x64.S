.intel_syntax noprefix
.text

.p2align 4
.globl bench_x87_arithmetic
bench_x87_arithmetic:
    fld1
    fld qword ptr [rip + .Lhalf]
    test rcx, rcx
    je .Larithmetic_done
.Larithmetic_loop:
    fadd st(1), st(0)
    fsub st(1), st(0)
    dec rcx
    jne .Larithmetic_loop
.Larithmetic_done:
    fstp st(0)
    fstp qword ptr [rsp + 8]
    mov rax, qword ptr [rsp + 8]
    ret

.p2align 4
.globl bench_x87_stack
bench_x87_stack:
    fld1
    test rcx, rcx
    je .Lstack_done
.Lstack_loop:
    fld st(0)
    fstp st(0)
    dec rcx
    jne .Lstack_loop
.Lstack_done:
    fstp qword ptr [rsp + 8]
    mov rax, qword ptr [rsp + 8]
    ret

.p2align 4
.globl bench_x87_transcendental
bench_x87_transcendental:
    fld qword ptr [rip + .Lquarter]
    test rcx, rcx
    je .Ltranscendental_done
.Ltranscendental_loop:
    fsin
    dec rcx
    jne .Ltranscendental_loop
.Ltranscendental_done:
    fstp qword ptr [rsp + 8]
    mov rax, qword ptr [rsp + 8]
    ret

.section .rdata,"dr"
.p2align 3
.Lhalf:
    .quad 0x3fe0000000000000
.Lquarter:
    .quad 0x3fd0000000000000
