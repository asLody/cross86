; INT 80h publishes an i386 syscall exit. Linux syscall dispatch and resume
; belong to the frontend rather than the ISA execution harness.
;
; Covers: int_imm8 i386 syscall exit.

@guest_mode x86
@stack
@exit syscall

[init.reg]
rip = 0x4000

[expect.reg]
rax = 4

--------
    mov eax, 4
    mov ebx, -1
    xor ecx, ecx
    xor edx, edx
    int 0x80
