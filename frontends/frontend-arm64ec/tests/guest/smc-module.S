.text
.p2align 4
.globl module_inline_smc
module_inline_smc:
  movb $0x22, 1f+1(%rip)
1:
  movl $0x11, %eax
  retq
