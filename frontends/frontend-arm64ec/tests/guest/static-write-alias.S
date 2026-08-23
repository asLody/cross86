.intel_syntax noprefix
.text

.globl static_write_alias_tail
.def static_write_alias_tail; .scl 2; .type 32; .endef
.seh_proc static_write_alias_tail
static_write_alias_tail:
    sub rsp, 0x200
    .seh_stackalloc 0x200
    .seh_endprologue

    xor eax, eax
    xor ebx, ebx
    xor ecx, ecx
    xor edx, edx
    xor ebp, ebp
    xor esi, esi
    lea rdi, [rip + success]
    mov r8d, 0x4e18
    lea r9, [rsp - 4]
    xor r10d, r10d
    lea r11, [rsp + 0x80]
    mov qword ptr [rsp], 0x4e00
    mov qword ptr [rsp + 8], 1
    mov qword ptr [rsp + 0x10], 0
    mov qword ptr [rsp + 0x5c], 0

    sar rbp, cl
    mov rbp, qword ptr [rsp + r10*2 + 0x10]
    sar al, 0x81
    rol rcx, 0x55
    setp al
    movsxd rbx, ebx
    adc rdi, rbx
    xchg r10b, al
    movzx esi, byte ptr [r9 + r10*8 - 4]
    lea r9, [r10 + r9 + 4]
    add r10d, r8d
    xor sil, bpl
    shl cx, 0x42
    adc r10w, dx
    dec dl
    xor sil, 0xbb
    xor sil, dl
    lea rbx, [r10 + rcx + 0x6b34e88]
    or dl, byte ptr [rsp + r10*4 - 0x13864]
    cdq
    ror sil, 1
    not bl
    dec sil
    xadd dword ptr [rsp + rdx + 9], r10d
    shr r8, 0xe3
    btr ecx, ecx
    xor bpl, sil
    lea rsi, [rsp + rsi + 0x18]
    add byte ptr [rsp + rdx*8 + 0xd], 9
    shl eax, 0xcf
    setne r8b
    xor rax, qword ptr [rdx + rsi]
    add byte ptr [rsp + rdx + 0xd], bh
    mov qword ptr [r11 + rdx*4 + 8], rax
    rol rbx, 6
    neg qword ptr [rsp + rdx + 8]
    mov qword ptr [rsp + rdx*2], -0x326d26d1
    lea r11, [rdx + r11 + 8]
    btr bx, 0x35
    adc r8b, 4
    mov qword ptr [rsp + rdx*2 + 0x10], rdx
    mov qword ptr [rsp + r8*8 - 0x20], rdi
    ret 0x10

success:
    mov ecx, 44
    jmp ExitProcess
.seh_endproc
