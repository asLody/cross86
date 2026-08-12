.text
.p2align 4
.globl context_resume_probe
context_resume_probe:
  pushq %rbx
  pushq %r12
  pushq %r15
  subq $0x60, %rsp
  movq %rcx, (%rsp)
  vmovdqu %xmm6, 0x10(%rsp)
  vmovdqu %xmm15, 0x20(%rsp)

  xorl %eax, %eax
.globl context_resume_fault
context_resume_fault:
  movl (%rax), %eax
.globl context_resume_target
context_resume_target:
  movq (%rsp), %rax
  movq %rbx, 0x00(%rax)
  movq %r12, 0x08(%rax)
  movq %r15, 0x10(%rax)
  pushfq
  popq %rdx
  movq %rdx, 0x18(%rax)
  vmovdqu %ymm6, 0x20(%rax)
  vmovdqu %ymm15, 0x40(%rax)

  vzeroupper
  vmovdqu 0x10(%rsp), %xmm6
  vmovdqu 0x20(%rsp), %xmm15
  addq $0x60, %rsp
  popq %r15
  popq %r12
  popq %rbx
  retq
