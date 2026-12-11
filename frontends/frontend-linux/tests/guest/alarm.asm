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
%ifdef SHARE
.spin:
    cmp byte [counter], 0
    je .spin
    xor edi, edi
    jmp exit_group
%else
    mov ebx, 1
.spin:
%rep 16
    xchg rbx, [counter+OFFSET]
%endrep
    jmp .spin
%endif
restorer:
    mov eax, 15
    syscall
fail:
    mov edi, 1
    jmp exit_group
handler:
%ifdef SHARE
    ; Expose a shared page while the private loop is suspended.
    mov eax, 9
    xor edi, edi
    mov esi, 4096
    mov edx, 3
    mov r10d, 0x21
    mov r8, -1
    xor r9d, r9d
    syscall
    test rax, rax
    js fail
    mov byte [counter], 1
    ret
%else
    xor edi, edi
%endif
exit_group:
    mov eax, 231
    syscall
