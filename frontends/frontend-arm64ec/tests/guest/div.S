.text
.p2align 4
.globl divide_by_zero
divide_by_zero:
  movl $1, %eax
  xorl %edx, %edx
  xorl %ecx, %ecx
  divl %ecx
  retq
