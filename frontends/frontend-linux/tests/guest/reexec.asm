bits 64
default rel
global _start

section .data
path: db '/proc/self/exe', 0
remaining: db 40, 0
args: dq path, remaining, 0

section .text
_start:
    cmp qword [rsp], 1
    je .again
    mov rdi, [rsp+16]
    mov al, [rdi]
    dec al
    jz .done
    mov [remaining], al
.again:
    mov eax, 59
    lea rdi, [path]
    lea rsi, [args]
    xor edx, edx
    syscall
    mov edi, 1
    jmp .exit
.done:
    xor edi, edi
.exit:
    mov eax, 231
    syscall
