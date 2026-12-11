[init.reg]
rax = 0x123456789ABC0000
rbx = 0x1111222233330001
rcx = 0xFFFFFFFFFFFFFFFF
rdx = 0
rsi = 0
rdi = 0x10000000

[init.map]
0x10000000 = rw, 256

[init.mem]
0x10000000 = FF FF 00 00

[expect.reg]
rax = 0x123456789ABC0001
rbx = 0x1111222233330000
rcx = 0xFFFFFFFFFFFF0000
rdx = 0x000000000000FFFF
rsi = 1

[expect.mem]
0x10000000 = 00 00 FF FF

--------
cmp ax, 1
inc ax
adc rsi, 0

cmp ax, ax
dec bx
adc rsi, 0

inc cx
dec dx
inc word [rdi]
dec word [rdi + 2]

hlt
