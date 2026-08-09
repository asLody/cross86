.text

.globl nested_outer
nested_outer:
    xor %eax, %eax
.globl nested_outer_fault
nested_outer_fault:
    mov (%rax), %eax
.globl nested_outer_resume
nested_outer_resume:
    mov $0x44, %eax
    ret

.globl nested_inner
nested_inner:
    mov $0x10, %eax
.globl nested_inner_fault
nested_inner_fault:
    mov (%rax), %eax
.globl nested_inner_resume
nested_inner_resume:
    mov $0x22, %eax
    ret
