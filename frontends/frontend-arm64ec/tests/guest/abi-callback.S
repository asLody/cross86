.text
.p2align 4

.macro check_xmm pattern, value
  movdqa \pattern(%r10), %xmm0
  pcmpeqb \value, %xmm0
  pmovmskb %xmm0, %r11d
  cmpl $0xffff, %r11d
  jne abi_callback_failed
.endm

.globl abi_callback_run
abi_callback_run:
  pushq %rbp
  pushq %rbx
  pushq %rdi
  pushq %rsi
  pushq %r12
  pushq %r13
  pushq %r14
  pushq %r15
  subq $0xc8, %rsp

  movdqa %xmm6, 0x20(%rsp)
  movdqa %xmm7, 0x30(%rsp)
  movdqa %xmm8, 0x40(%rsp)
  movdqa %xmm9, 0x50(%rsp)
  movdqa %xmm10, 0x60(%rsp)
  movdqa %xmm11, 0x70(%rsp)
  movdqa %xmm12, 0x80(%rsp)
  movdqa %xmm13, 0x90(%rsp)
  movdqa %xmm14, 0xa0(%rsp)
  movdqa %xmm15, 0xb0(%rsp)

  movabsq $0x1122334455667788, %rbp
  movabsq $0x2132435465768798, %rbx
  movabsq $0x31425364758697a8, %rdi
  movabsq $0x415263748596a7b8, %rsi
  movabsq $0x5162738495a6b7c8, %r12
  movabsq $0x61728394a5b6c7d8, %r13
  movabsq $0x718293a4b5c6d7e8, %r14
  movabsq $0x8192a3b4c5d6e7f8, %r15

  movdqa abi_xmm_patterns+0x00(%rip), %xmm6
  movdqa abi_xmm_patterns+0x10(%rip), %xmm7
  movdqa abi_xmm_patterns+0x20(%rip), %xmm8
  movdqa abi_xmm_patterns+0x30(%rip), %xmm9
  movdqa abi_xmm_patterns+0x40(%rip), %xmm10
  movdqa abi_xmm_patterns+0x50(%rip), %xmm11
  movdqa abi_xmm_patterns+0x60(%rip), %xmm12
  movdqa abi_xmm_patterns+0x70(%rip), %xmm13
  movdqa abi_xmm_patterns+0x80(%rip), %xmm14
  movdqa abi_xmm_patterns+0x90(%rip), %xmm15

  callq qsort

  movl $1, %eax
  movabsq $0x1122334455667788, %r10
  cmpq %r10, %rbp
  jne abi_callback_failed
  movabsq $0x2132435465768798, %r10
  cmpq %r10, %rbx
  jne abi_callback_failed
  movabsq $0x31425364758697a8, %r10
  cmpq %r10, %rdi
  jne abi_callback_failed
  movabsq $0x415263748596a7b8, %r10
  cmpq %r10, %rsi
  jne abi_callback_failed
  movabsq $0x5162738495a6b7c8, %r10
  cmpq %r10, %r12
  jne abi_callback_failed
  movabsq $0x61728394a5b6c7d8, %r10
  cmpq %r10, %r13
  jne abi_callback_failed
  movabsq $0x718293a4b5c6d7e8, %r10
  cmpq %r10, %r14
  jne abi_callback_failed
  movabsq $0x8192a3b4c5d6e7f8, %r10
  cmpq %r10, %r15
  jne abi_callback_failed

  leaq abi_xmm_patterns(%rip), %r10
  check_xmm 0x00, %xmm6
  check_xmm 0x10, %xmm7
  check_xmm 0x20, %xmm8
  check_xmm 0x30, %xmm9
  check_xmm 0x40, %xmm10
  check_xmm 0x50, %xmm11
  check_xmm 0x60, %xmm12
  check_xmm 0x70, %xmm13
  check_xmm 0x80, %xmm14
  check_xmm 0x90, %xmm15
  jmp abi_callback_restore

abi_callback_failed:
  xorl %eax, %eax

abi_callback_restore:
  movdqa 0x20(%rsp), %xmm6
  movdqa 0x30(%rsp), %xmm7
  movdqa 0x40(%rsp), %xmm8
  movdqa 0x50(%rsp), %xmm9
  movdqa 0x60(%rsp), %xmm10
  movdqa 0x70(%rsp), %xmm11
  movdqa 0x80(%rsp), %xmm12
  movdqa 0x90(%rsp), %xmm13
  movdqa 0xa0(%rsp), %xmm14
  movdqa 0xb0(%rsp), %xmm15
  addq $0xc8, %rsp
  popq %r15
  popq %r14
  popq %r13
  popq %r12
  popq %rsi
  popq %rdi
  popq %rbx
  popq %rbp
  retq

.section .rdata,"dr"
.p2align 4
abi_xmm_patterns:
  .quad 0x0011223344556677, 0x8899aabbccddeeff
  .quad 0x1021324354657687, 0x98a9bacbdcedfe0f
  .quad 0x2031425364758697, 0xa8b9cadbecfd0e1f
  .quad 0x30415263748596a7, 0xb8c9daebfc0d1e2f
  .quad 0x405162738495a6b7, 0xc8d9eafb0c1d2e3f
  .quad 0x5061728394a5b6c7, 0xd8e9fa0b1c2d3e4f
  .quad 0x60718293a4b5c6d7, 0xe8f90a1b2c3d4e5f
  .quad 0x708192a3b4c5d6e7, 0xf8091a2b3c4d5e6f
  .quad 0x8091a2b3c4d5e6f7, 0x08192a3b4c5d6e7f
  .quad 0x90a1b2c3d4e5f607, 0x18293a4b5c6d7e8f
