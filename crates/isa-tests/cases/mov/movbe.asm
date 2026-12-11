; MOVBE load/store coverage for all scalar widths.
; Covers: movbe_r16_m16, movbe_r32_m32, movbe_r64_m64,
;         movbe_m16_r16, movbe_m32_r32, movbe_m64_r64

[init.reg]
rdi = 0x10000000
r8 = 0x1122334455667788
r9 = 0xffffffffffffffff
r10 = 0
rax = 0x89ab
rsi = 0x01234567
rbx = 0x8899aabbccddeeff

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 12 34 56 78 9a bc de f0 11 22 33 44 55 66 77 88

[expect.reg]
r8 = 0x1122334455661234
r9 = 0x0000000056789abc
r10 = 0xdef0112233445566

[expect.mem]
0x10000010 = 89 ab
0x10000014 = 01 23 45 67
0x10000018 = 88 99 aa bb cc dd ee ff

--------
movbe r8w, [rdi]
movbe r9d, [rdi + 2]
movbe r10, [rdi + 6]
movbe [rdi + 0x10], ax
movbe [rdi + 0x14], esi
movbe [rdi + 0x18], rbx
hlt
