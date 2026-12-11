.text
.p2align 4
.globl unaligned_load64
unaligned_load64:
  movq 1(%rcx), %rax
  retq

.p2align 4
.globl unaligned_store64
unaligned_store64:
  movq %rdx, 1(%rcx)
  retq
