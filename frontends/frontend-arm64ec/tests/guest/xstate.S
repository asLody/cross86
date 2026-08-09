.text
.p2align 4

.globl direct_xsave64
direct_xsave64:
  movl %edx, %eax
  xorl %edx, %edx
  xsave64 (%rcx)
  retq

.globl direct_xrstor64
direct_xrstor64:
  movl %edx, %eax
  xorl %edx, %edx
  xrstor64 (%rcx)
  retq

.globl direct_fxsave64
direct_fxsave64:
  fxsave64 (%rcx)
  retq

.globl direct_fxrstor64
direct_fxrstor64:
  fxrstor64 (%rcx)
  retq
