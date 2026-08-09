.text
.p2align 4
.globl direct_nt_query_system_time
direct_nt_query_system_time:
  movl %ecx, %eax
  movq %rdx, %r10
  movq %rdx, %rcx
  syscall
  retq
