; Test all 16 CMOVcc conditions with 16-bit destinations.
; Covers: cmovo_r16_rm16, cmovno_r16_rm16, cmovb_r16_rm16, cmovae_r16_rm16,
;         cmove_r16_rm16, cmovne_r16_rm16, cmovbe_r16_rm16, cmova_r16_rm16,
;         cmovs_r16_rm16, cmovns_r16_rm16, cmovp_r16_rm16, cmovnp_r16_rm16,
;         cmovl_r16_rm16, cmovge_r16_rm16, cmovle_r16_rm16, cmovg_r16_rm16

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[expect.mem]
0x10000000 = 01 01 01 01 01 01 01 01 01 01 01 01 01 01 01 01

--------
mov bx, 1

; O
mov ax, 0x7FFF
add ax, 1
mov cx, 0
cmovo cx, bx
mov byte [rdi + 0x00], cl

; NO / AE / NE / A / NS / GE / G
mov ax, 5
cmp ax, 3

mov cx, 0
cmovno cx, bx
mov byte [rdi + 0x01], cl

mov cx, 0
cmovae cx, bx
mov byte [rdi + 0x03], cl

mov cx, 0
cmovne cx, bx
mov byte [rdi + 0x05], cl

mov cx, 0
cmova cx, bx
mov byte [rdi + 0x07], cl

mov cx, 0
cmovns cx, bx
mov byte [rdi + 0x09], cl

mov cx, 0
cmovge cx, bx
mov byte [rdi + 0x0D], cl

mov cx, 0
cmovg cx, bx
mov byte [rdi + 0x0F], cl

; B / BE / S / L / LE
mov ax, 3
cmp ax, 5

mov cx, 0
cmovb cx, bx
mov byte [rdi + 0x02], cl

mov cx, 0
cmovbe cx, bx
mov byte [rdi + 0x06], cl

mov cx, 0
cmovs cx, bx
mov byte [rdi + 0x08], cl

mov cx, 0
cmovl cx, bx
mov byte [rdi + 0x0C], cl

mov cx, 0
cmovle cx, bx
mov byte [rdi + 0x0E], cl

; E
mov ax, 5
cmp ax, 5
mov cx, 0
cmove cx, bx
mov byte [rdi + 0x04], cl

; P
mov ax, 3
test ax, 3
mov cx, 0
cmovp cx, bx
mov byte [rdi + 0x0A], cl

; NP
mov ax, 1
test ax, 1
mov cx, 0
cmovnp cx, bx
mov byte [rdi + 0x0B], cl

hlt
