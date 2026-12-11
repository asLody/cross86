.text
.p2align 2

.global _divide_fault
_divide_fault:
  xor %edx, %edx
  mov $1, %eax
  div %edx
  ret
