.text

.p2align 4
.globl imul16_flags
imul16_flags:
  testl %r8d, %r8d
  imulw %dx, %cx
  pushfq
  popq %rax
  retq

.p2align 4
.globl imul32_flags
imul32_flags:
  testl %r8d, %r8d
  imull %edx, %ecx
  pushfq
  popq %rax
  retq

.p2align 4
.globl imul64_flags
imul64_flags:
  testl %r8d, %r8d
  imulq %rdx, %rcx
  pushfq
  popq %rax
  retq
