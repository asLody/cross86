.text
.p2align 4
.globl adx_multiply
adx_multiply:
  pushq %r12
  pushq %r13
  movq %rdx, %rax
  movq %r8, %rdx
  xorq %r13, %r13
  mulxq (%rax), %r11, %r12
  movq %r11, (%rcx)
  mulxq 8(%rax), %r9, %r10
  movq %r13, %r11
  adcxq %r9, %r12
  adoxq %r10, %r11
  movq %r12, 8(%rcx)
  mulxq 16(%rax), %r9, %r10
  movq %r13, %r12
  adcxq %r9, %r11
  adoxq %r10, %r12
  movq %r11, 16(%rcx)
  mulxq 24(%rax), %r9, %r10
  movq %r13, %r11
  adcxq %r9, %r12
  adoxq %r10, %r11
  movq %r12, 24(%rcx)
  mulxq 32(%rax), %r9, %r10
  movq %r13, %r12
  adcxq %r9, %r11
  adoxq %r10, %r12
  movq %r11, 32(%rcx)
  mulxq 40(%rax), %r9, %r10
  movq %r13, %r11
  adcxq %r9, %r12
  adoxq %r10, %r11
  adcxq %r13, %r11
  movq %r12, 40(%rcx)
  movq %r11, 48(%rcx)
  popq %r13
  popq %r12
  retq

.p2align 4
.globl adx_multiply_checked
adx_multiply_checked:
  pushq %rbx
  movq %rsp, %rbx
  subq $32, %rsp
  callq adx_multiply
  addq $32, %rsp
  cmpq %rbx, %rsp
  setne %al
  movzbl %al, %eax
  popq %rbx
  retq

.p2align 4
.globl pext_subtract
pext_subtract:
  pushq %r12
  xorq %rax, %rax
  movq (%r8), %r12
  movq (%rdx), %r10
  pextq %r9, %r12, %r12
  subq %r12, %r10
  movq 8(%r8), %r12
  movq 8(%rdx), %r11
  pextq %r9, %r12, %r12
  movq %r10, (%rcx)
  sbbq %r12, %r11
  movq 16(%r8), %r10
  movq 16(%rdx), %r12
  pextq %r9, %r10, %r10
  movq %r11, 8(%rcx)
  sbbq %r10, %r12
  movq 24(%r8), %r11
  movq 24(%rdx), %r10
  pextq %r9, %r11, %r11
  movq %r12, 16(%rcx)
  sbbq %r11, %r10
  movq 32(%r8), %r12
  movq 32(%rdx), %r11
  pextq %r9, %r12, %r12
  movq %r10, 24(%rcx)
  sbbq %r12, %r11
  movq 40(%r8), %r10
  movq 40(%rdx), %r12
  pextq %r9, %r10, %r10
  movq %r11, 32(%rcx)
  sbbq %r10, %r12
  movq %r12, 40(%rcx)
  sbbq $0, %rax
  popq %r12
  retq
