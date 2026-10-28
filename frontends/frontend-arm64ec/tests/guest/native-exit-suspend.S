.text
.p2align 4
.globl native_exit_with_doorbell
native_exit_with_doorbell:
    subq $0x28, %rsp
    movq %rcx, %r11
    movq %rdx, %r10
    movq %r8, %rcx
    movl %r9d, (%r10)
    callq *%r11
    addq $0x28, %rsp
    retq
