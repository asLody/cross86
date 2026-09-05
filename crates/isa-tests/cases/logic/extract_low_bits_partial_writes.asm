; Masks may ignore an inserted field, but must retain bits spanning both sources.
[init.reg]
rax = 0xfedcba98765432d0
r11 = 0x8000000000000000
r12 = 0x11223344556677d0
r13 = 0x88776655aabbabcd
r14 = 0x1122334455660180
r15 = 0xa5abcdef12345678

[expect.reg]
rax = 2
r11 = 1
r12 = 2
r13 = 0x1e
r14 = 0x140
r15 = 0xabcd
--------
shr r12b, 5
and r12d, 3
shr r13w, 5
and r13, 0x1f
shr r14b, 1
and r14d, 0x1ff
shr rax, 5
mov ah, 0xff
and eax, 3
shr r15, 40
and r15d, 0xffff
shr r11, 63
and r11d, 1
hlt
