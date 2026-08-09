; Reproduces the PyDict_Contains hot-path shape where a compare feeds only a
; cold branch, then fallthrough immediately defines a new flag producer.

mov rax, [r14]
cmp r8, rax
je a
cmp rbx, [rax+0x18]
je b
mov rdx, rbx
shr rdx, 5
a:
ret
b:
ret
