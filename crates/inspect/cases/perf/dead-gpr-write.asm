; Full-width register writes overwritten before any read should not reach host code.
mov eax, 1
mov eax, 2
mov r10, rax
mov r10d, 3
lea r11, [rax + rbx * 2 + 8]
mov r11d, 4
ret
