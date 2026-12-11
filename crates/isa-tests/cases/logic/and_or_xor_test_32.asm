[init.reg]
rax = 0x00FF00FF
rbx = 0x0F0F0F0F
rcx = 0xFF00FF00
rdx = 0x0F0F0F0F
rsi = 0xAAAAAAAA
r8 = 0x55555555
r9 = 0xFFFFFFFF
rdi = 0x10000000

[init.map]
0x10000000 = rw, 256

[expect.reg]
rax = 0x000F000F
rbx = 0x0F0F0F0F
rcx = 0xF00FF00F
rdx = 0x0F0F0F0F
rsi = 0xFFFFFFFF
r8 = 0x55555555
r9 = 0
--------
and eax, ebx
or esi, r8d
xor ecx, edx
xor r9d, r9d
test eax, eax
hlt
