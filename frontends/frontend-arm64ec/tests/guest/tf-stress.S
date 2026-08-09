.text
.p2align 4
.globl tf_control_flow
.globl tf_after_move
.globl tf_after_add
.globl tf_after_cmp
.globl tf_after_jcc
.globl tf_taken
.globl tf_subroutine
.globl tf_before_ret
.globl tf_after_call
.globl tf_after_rep
tf_control_flow:
  pushq %rdi
  movq %rcx, %rdi
  movl $7, %ecx
  movl $0x5a, %eax
  pushfq
  orq $0x100, (%rsp)
  popfq
  movl $1, %r8d
tf_after_move:
  addl $2, %r8d
tf_after_add:
  cmpl $3, %r8d
tf_after_cmp:
  jne tf_control_failed
tf_after_jcc:
  jmp tf_taken
tf_control_failed:
  ud2
tf_taken:
  call tf_subroutine
tf_after_call:
  rep stosb
tf_after_rep:
  movl %r8d, %eax
  popq %rdi
  retq

tf_subroutine:
  incl %r8d
tf_before_ret:
  retq

.p2align 4
.globl tf_fault_priority
.globl tf_div_instruction
.globl tf_after_div
.globl tf_after_recovery
tf_fault_priority:
  xorl %eax, %eax
  xorl %edx, %edx
  pushfq
  orq $0x100, (%rsp)
  popfq
tf_div_instruction:
  divq %rcx
tf_after_div:
  movl $42, %eax
tf_after_recovery:
  retq

.p2align 4
.globl tf_breakpoint_priority
.globl tf_int3_instruction
.globl tf_after_int3
.globl tf_after_nop
tf_breakpoint_priority:
  pushfq
  orq $0x100, (%rsp)
  popfq
tf_int3_instruction:
  int3
tf_after_int3:
  nop
tf_after_nop:
  xorl %eax, %eax
  retq
