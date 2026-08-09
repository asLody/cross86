; Test 8-bit / 16-bit SHL/SAL immediate counts larger than the operand width.
;
; Covers:
;   - shl_rm8_imm8 with count > 8
;   - sal_rm16_imm8 with count > 16
;   - defined result flags (ZF/SF/PF) for these large-count cases

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[expect.reg]
rdi = 0x10000000

[expect.mem]
0x10000000 = 01 00 01 00 01 00 01 00 00

--------
mov al, 0x81
shl al, 9
setz byte [rdi + 0]
sets byte [rdi + 1]
setp byte [rdi + 2]
mov byte [rdi + 3], al

mov ax, 0x8001
sal ax, 17
setz byte [rdi + 4]
sets byte [rdi + 5]
setp byte [rdi + 6]
mov word [rdi + 7], ax

hlt
