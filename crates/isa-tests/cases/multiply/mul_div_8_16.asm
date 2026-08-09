; Test newly added 8-bit / 16-bit multiply and divide forms.
; Covers: mul_rm8, imul_rm8, mul_rm16, imul_rm16,
;         imul_r16_rm16, imul_r16_rm16_imm8, imul_r16_rm16_imm16,
;         div_rm8, idiv_rm8, div_rm16, idiv_rm16

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000020 = 05 00 05

[expect.mem]
0x10000000 = 2A 00
0x10000002 = EB FF
0x10000004 = 14 00 00 00
0x10000008 = F1 FF FF FF
0x1000000C = 08 02
0x1000000E = FD FE
0x10000010 = 03 00 02 00
0x10000014 = FD FF FE FF
0x10000018 = 2A 00
0x1000001A = F6 FF
0x1000001C = E8 03

--------
mov al, 6
mov bl, 7
mul bl
mov [rdi + 0x00], ax

mov al, -3
imul bl
mov [rdi + 0x02], ax

mov ax, 4
mul word [rdi + 0x20]
mov [rdi + 0x04], ax
mov [rdi + 0x06], dx

mov ax, -3
imul word [rdi + 0x20]
mov [rdi + 0x08], ax
mov [rdi + 0x0A], dx

mov ax, 42
div byte [rdi + 0x22]
mov [rdi + 0x0C], ax

mov ax, -17
idiv byte [rdi + 0x22]
mov [rdi + 0x0E], ax

xor dx, dx
mov ax, 17
div word [rdi + 0x20]
mov [rdi + 0x10], ax
mov [rdi + 0x12], dx

mov dx, -1
mov ax, -17
idiv word [rdi + 0x20]
mov [rdi + 0x14], ax
mov [rdi + 0x16], dx

mov bx, 6
mov cx, 7
imul bx, cx
mov [rdi + 0x18], bx

imul si, word [rdi + 0x20], -2
mov [rdi + 0x1A], si

imul bp, word [rdi + 0x20], 200
mov [rdi + 0x1C], bp

hlt
