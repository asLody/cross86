[init.reg]
rax = 0x11223344556600F0
rbx = 0x8877665544330001
rcx = 0x123456789ABC8000
rdx = 0
r8 = 0
r9 = 0
rdi = 0x10000000

[init.map]
0x10000000 = rw, 256

[init.mem]
0x10000000 = FF 00 01 00

[expect.reg]
rax = 0x112233445566FF0F
rbx = 0x887766554433FFFF
rcx = 0x123456789ABC8000
rdx = 1
r8 = 0
r9 = 1

[expect.mem]
0x10000000 = 00 FF FF FF

--------
not ax
not word [rdi]

neg bx
setc dl
seto r8b

neg cx
seto r9b

neg word [rdi + 2]

hlt
