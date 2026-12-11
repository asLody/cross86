bits 64
global _start

section .text
_start:
    mov eax, 33
    mov edi, 1
    mov esi, 3
    syscall
    cmp eax, 3
    jne fail
    mov eax, 292
    mov edi, 3
    mov esi, 4
    xor edx, edx
    syscall
    cmp eax, 4
    jne fail
    xor edi, edi
    jmp finish
fail:
    mov edi, 1
finish:
    mov eax, 231
    syscall
