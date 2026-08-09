; Test 8-bit / 16-bit XCHG family.
; Covers: xchg_rm8_r8, xchg_rm16_r16, xchg_r16_ax

[init.reg]
rax = 0x1122334455667788
rbx = 0x99AABBCCDDEEFF00
rcx = 0x0000000000001234
rdx = 0x0000000000005678
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = AA
0x10000008 = 78 56

[expect.reg]
rax = 0x1122334455667788
rbx = 0x99AABBCCDDEEFFAA
rcx = 0x0000000000005678
rdx = 0x0000000000005678

[expect.mem]
0x10000000 = 00
0x10000008 = 34 12

--------
xchg byte [rdi], bl       ; bl=0x00, [mem]=0xAA
xchg word [rdi + 8], cx   ; cx=0x1234, [mem]=0x5678
xchg ax, dx               ; ax=0x5678, dx=0x1234
xchg ax, dx               ; ax=0x1234, dx=0x5678
hlt
