bits 64
default rel
global _start

section .data
action: dq handler, 0x04000000, restorer, 0
timer: dq 0, 0, 0, 10000
align 64
counter: times 4 dq 0

section .text
_start:
    mov eax, 13
    mov edi, 14
    lea rsi, [action]
    xor edx, edx
    mov r10d, 8
    syscall
    test eax, eax
    jnz fail
    mov eax, 38
    xor edi, edi
    lea rsi, [timer]
    xor edx, edx
    syscall
    test eax, eax
    jnz fail
    mov ebx, 1
.spin:
%rep 16
    xchg rbx, [counter+OFFSET]
%endrep
    jmp .spin
restorer:
    mov eax, 15
    syscall
fail:
    mov edi, 1
    jmp exit_group
handler:
    xor edi, edi
exit_group:
    mov eax, 231
    syscall
