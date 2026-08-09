.text
.p2align 4
.globl rep_movs_fault
rep_movs_fault:
  pushq %rsi
  pushq %rdi
  movq %rcx, %rsi
  movq %rdx, %rdi
  movq %r8, %rcx
  cld
.globl rep_movs_fault_ip
rep_movs_fault_ip:
  rep movsb
  popq %rdi
  popq %rsi
  retq
