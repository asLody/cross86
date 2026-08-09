.text
.p2align 4
.globl misaligned_native_call
misaligned_native_call:
  subq $0x20, %rsp
  callq *%rcx
  addq $0x20, %rsp
  retq
