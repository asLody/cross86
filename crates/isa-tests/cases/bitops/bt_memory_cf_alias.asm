[init.reg]
rcx = 0x10000040
rdx = 0
r10 = 0x10000000
r11 = 0

[init.map]
0x10000000 = rw, 256

[init.mem]
0x10000000 = 00 04 00 00
0x10000050 = 11 11 11 11 11 11 11 11
0x10000060 = 00 00 00 00 00 00 00 00

[expect.reg]
rdx = 0x1111111111111111
r10 = 0x10000000

--------
xor r10, r11
xor edx, edx
bt dword [r10], 10
setae dl
shl edx, 4
mov rdx, [rcx + rdx + 0x10]
hlt
