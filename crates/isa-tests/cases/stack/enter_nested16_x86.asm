; Test nested 16-bit ENTER/LEAVE semantics in x86 mode.
; Covers: enterw_imm16_imm8, leavew

@guest_mode x86
@stack

[init.map]
0x20000000 = rw, 4096

[init.reg]
rsp = 0x10001f00
rbp = 0x10001ef0
rdi = 0x20000000

[init.mem]
0x10001eee = B2 A1

[expect.reg]
rsp = 0x10001f00
rbp = 0x10001ef0

[expect.mem]
0x20000000 = 01 01 01

--------
mov ax, bp
o16 enter 8, 2

cmp word [ebp], ax
sete al
mov [edi], al

cmp word [ebp - 2], 0xA1B2
sete al
mov [edi + 1], al

cmp word [ebp - 4], bp
sete al
mov [edi + 2], al

o16 leave

hlt
