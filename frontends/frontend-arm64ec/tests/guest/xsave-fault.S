.text
.p2align 4
.globl xsave_fault_run
.globl xrstor_fault_run
.globl fxsave_fault_run
.globl fxrstor_fault_run
.globl xsave_fault_instruction
.globl xrstor_fault_instruction
.globl fxsave_fault_instruction
.globl fxrstor_fault_instruction
xsave_fault_run:
  movl $7, %eax
  xorl %edx, %edx
xsave_fault_instruction:
  xsave64 (%rcx)
  retq

xrstor_fault_run:
  movl $7, %eax
  xorl %edx, %edx
xrstor_fault_instruction:
  xrstor64 (%rcx)
  retq

fxsave_fault_run:
fxsave_fault_instruction:
  fxsave64 (%rcx)
  retq

fxrstor_fault_run:
fxrstor_fault_instruction:
  fxrstor64 (%rcx)
  retq
