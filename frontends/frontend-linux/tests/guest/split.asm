bits 64
default rel
global _start
%define COUNT 30000

section .bss
alignb 64
storage: resb 64
ready: resd 1
done: resd 1
alignb 16
resb 65536
stack_top:

section .text
_start:
    mov eax, 56
    mov edi, 0x10900             ; VM | SIGHAND | THREAD
    lea rsi, [stack_top]
    syscall
    test rax, rax
    js fail
    jz reader
    mov ecx, COUNT
    mov rbx, 0x100000001
.wait:
    cmp dword [ready], 0
    je .wait
.write:
    lock add qword [storage+12], rbx
    dec ecx
    jnz .write
.finish:
    cmp dword [done], 0
    je .finish
    cmp dword [storage+12], COUNT
    jne fail
    cmp dword [storage+16], COUNT
    jne fail
    xor edi, edi
    jmp exit_group
reader:
    mov dword [ready], 1
.read:
    ; The later high word can advance, but must never trail the low word.
    mov eax, [storage+12]
    mfence
    mov edx, [storage+16]
    cmp edx, eax
    jb fail
    cmp edx, COUNT
    jb .read
    mov dword [done], 1
    xor edi, edi
    mov eax, 60
    syscall
fail:
    mov edi, 1
exit_group:
    mov eax, 231
    syscall
