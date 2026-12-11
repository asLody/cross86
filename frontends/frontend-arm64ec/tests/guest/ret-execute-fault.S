.data
.p2align 3
.globl ret_fault_rsp
ret_fault_rsp:
  .quad 0

.text
.p2align 4
.globl ret_to_unmapped
ret_to_unmapped:
  movq %rsp, ret_fault_rsp(%rip)
  movq $0x4e1c, (%rsp)
  retq $0x10
