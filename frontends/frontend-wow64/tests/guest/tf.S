.text
.p2align 4
.globl _tf_control_flow
.globl _tf_after_move
.globl _tf_after_add
.globl _tf_after_cmp
.globl _tf_after_jcc
.globl _tf_taken
.globl _tf_subroutine
.globl _tf_before_ret
.globl _tf_after_call
_tf_control_flow:
  pushl %edi
  pushl %ebx
  movl 12(%esp), %edi
  pushfl
  orl $0x100, (%esp)
  popfl
  movl $1, %ebx
_tf_after_move:
  addl $2, %ebx
_tf_after_add:
  cmpl $3, %ebx
_tf_after_cmp:
  jne _tf_control_failed
_tf_after_jcc:
  jmp _tf_taken
_tf_control_failed:
  ud2
_tf_taken:
  calll _tf_subroutine
_tf_after_call:
  movb $0x5a, (%edi)
  movl %ebx, %eax
  popl %ebx
  popl %edi
  retl

_tf_subroutine:
  incl %ebx
_tf_before_ret:
  retl

.p2align 4
.globl _tf_fault_priority
.globl _tf_fault_instruction
.globl _tf_fault_recovered
.globl _tf_fault_after_move
_tf_fault_priority:
  xorl %eax, %eax
  xorl %edx, %edx
  movl 4(%esp), %ecx
  pushfl
  orl $0x100, (%esp)
  popfl
_tf_fault_instruction:
  divl %ecx
_tf_fault_recovered:
  movl $42, %eax
_tf_fault_after_move:
  retl

.p2align 4
.globl _tf_breakpoint_priority
.globl _tf_breakpoint
.globl _tf_after_breakpoint
.globl _tf_after_nop
_tf_breakpoint_priority:
  pushfl
  orl $0x100, (%esp)
  popfl
_tf_breakpoint:
  int3
_tf_after_breakpoint:
  nop
_tf_after_nop:
  xorl %eax, %eax
  retl
