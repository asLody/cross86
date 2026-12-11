bits 64
default rel
global _start

section .data
timer: dq 0, 0, 60, 0

section .text
_start:
    mov ebp, 32
.again:
    mov eax, 37
    mov edi, 60
    syscall
    test eax, eax
    js fail
    mov eax, 38
    xor edi, edi
    lea rsi, [timer]
    xor edx, edx
    syscall
    test eax, eax
    jnz fail
    dec ebp
    jnz .again
    xor edi, edi
    jmp exit_group
fail:
    mov edi, 1
exit_group:
    mov eax, 231
    syscall
    ud2
