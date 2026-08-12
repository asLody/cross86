.text
.p2align 4

.globl xstate_only_run
.globl xstate_only_fault
.globl xstate_only_resume
xstate_only_run:
  pushq %rsi
  movq %rcx, %rsi
  vpxor %ymm6, %ymm6, %ymm6
  xorl %eax, %eax
xstate_only_fault:
  movl (%rax), %eax
xstate_only_resume:
  vmovdqu %ymm6, (%rsi)
  vzeroupper
  popq %rsi
  retq
