; Test POPCNT/LZCNT/TZCNT across 16/32/64-bit widths.
; Covers: popcnt_r16_rm16, popcnt_r32_rm32, popcnt_r64_rm64,
;         lzcnt_r16_rm16, lzcnt_r32_rm32, lzcnt_r64_rm64,
;         tzcnt_r16_rm16, tzcnt_r32_rm32, tzcnt_r64_rm64.

[init.reg]
rsi = 0x10000000
rdi = 0x10000100
rbx = 0x1122334455660000
rcx = 0x0000000080000001
rdx = 0x0000000080000000
r8 = 0x0000000000000000
r9 = 0xAABBCCDDEEFF8000
r10 = 0x0000000000000000
r11 = 0x0123456789AB0000
r12 = 0x0000000000000001
r13 = 0x0000000000000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = F0 F0 F0 F0 F0 F0 F0 F0
0x10000008 = 00 00 00 00 00 00 F0 00
0x10000010 = 00 10 00 00 00 00 00 00

[expect.reg]
rbx = 0x1122334455660000
rcx = 0x0000000000000002
rdx = 0x0000000000000000
r8 = 0x0000000000000020
r9 = 0xAABBCCDDEEFF0000
r10 = 0x0000000000000008
r11 = 0x0123456789AB0010
r12 = 0x0000000000000000
r13 = 0x000000000000000C

[expect.mem]
0x10000100 = 42 00 02 00 02 00 00 01 00 01 00 00 01 00 00 01 00 00

--------
; POPCNT: all status flags clear, with ZF reflecting whether the count is 0.
popcnt bx, bx
lahf
mov [rdi + 0], ah
seto byte [rdi + 1]

popcnt ecx, ecx
lahf
mov [rdi + 2], ah
seto byte [rdi + 3]

popcnt r8, qword [rsi + 0]
lahf
mov [rdi + 4], ah
seto byte [rdi + 5]

; LZCNT: CF = (src == 0), ZF = (result == 0).
lzcnt r9w, r9w
setc byte [rdi + 6]
setz byte [rdi + 7]

lzcnt edx, edx
setc byte [rdi + 8]
setz byte [rdi + 9]

lzcnt r10, qword [rsi + 8]
setc byte [rdi + 10]
setz byte [rdi + 11]

; TZCNT: CF = (src == 0), ZF = (result == 0).
tzcnt r11w, r11w
setc byte [rdi + 12]
setz byte [rdi + 13]

tzcnt r12d, r12d
setc byte [rdi + 14]
setz byte [rdi + 15]

tzcnt r13, qword [rsi + 16]
setc byte [rdi + 16]
setz byte [rdi + 17]

hlt
