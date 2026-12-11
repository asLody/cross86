.text
.p2align 4
.globl call_null
call_null:
  xorl %eax, %eax
  callq *%rax
  retq
