; Test BOUND in x86 mode.
; Covers 16-bit and 32-bit in-range forms and checks that flags are preserved.

@guest_mode x86
@stack

[init.reg]
rdi = 0x10010000
rflags = 0x202
rsp = 0x10001000

[init.map]
0x10010000 = rw, 4096

[expect.mem]
0x10010000 = fb ff 0a 00 07 00 45 00 9c ff ff ff 32 00 00 00 45 00 00 00 19 00 00 00

--------
mov word [edi + 0x00], -5
mov word [edi + 0x02], 10
mov ax, 7
mov bl, 1
sub bl, 1
stc
o16 bound ax, [edi + 0x00]
mov [edi + 0x04], ax
pushfd
pop edx
and edx, 0x8D5
mov [edi + 0x06], dx

mov dword [edi + 0x08], -100
mov dword [edi + 0x0C], 50
mov eax, 25
mov bl, 1
sub bl, 1
stc
bound eax, [edi + 0x08]
pushfd
pop edx
and edx, 0x8D5
mov [edi + 0x10], edx
mov [edi + 0x14], eax

hlt
