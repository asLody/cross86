.text
.p2align 4
.globl read_random
read_random:
  rdrandq %rax
  setc (%rcx)
  retq
