.text
.p2align 4
.globl xsave_fault_run
.globl xsave_fault_instruction
xsave_fault_run:
  movl $7, %eax
  xorl %edx, %edx
xsave_fault_instruction:
  xsave64 (%rcx)
  retq
