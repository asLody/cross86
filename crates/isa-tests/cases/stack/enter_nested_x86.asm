; Test nested 32-bit ENTER/LEAVE semantics in x86 mode.
; Covers: enterd_imm16_imm8, leaved

@guest_mode x86
@stack

[init.map]
0x20000000 = rw, 4096

[init.reg]
rsp = 0x10001ff0
rbp = 0x10001fd0
rdi = 0x20000000

[init.mem]
0x10001fcc = u32:0x11223344
0x10001fc8 = u32:0x55667788

[expect.reg]
rsp = 0x10001ff0
rbp = 0x10001fd0

[expect.mem]
0x20000000 = 01 01 01 01

--------
mov eax, ebp
enter 16, 3

mov ebx, [ebp]
cmp ebx, eax
sete al
mov [edi], al

mov ebx, [ebp - 4]
cmp ebx, 0x11223344
sete al
mov [edi + 1], al

mov ebx, [ebp - 8]
cmp ebx, 0x55667788
sete al
mov [edi + 2], al

mov ebx, [ebp - 12]
cmp ebx, ebp
sete al
mov [edi + 3], al

leave

hlt
