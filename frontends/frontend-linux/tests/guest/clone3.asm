bits 64
default rel
global _start

section .data
args: dq 0x4100, 0, 0, 0, 17, stack_base, 65536, 0, 0, 0, 0
result: dd 0
status: dd 0
section .bss
alignb 16
stack_base: resb 65536

section .text
_start:
    mov eax, 435
    lea rdi, [args]
    mov esi, 88
    syscall
    test rax, rax
    js fail
    jz child
    cmp dword [result], 1234
    jne fail
    mov edi, eax
    lea rsi, [status]
    xor edx, edx
    xor r10d, r10d
    mov eax, 61
    syscall
    cmp eax, edi
    jne fail
    cmp dword [status], 0x2a00
    jne fail
    xor edi, edi
    jmp exit
child:
    mov dword [result], 1234
    mov edi, 42
    jmp exit
fail:
    mov edi, 1
exit:
    mov eax, 60
    syscall
