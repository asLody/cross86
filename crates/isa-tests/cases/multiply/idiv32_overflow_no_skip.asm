[init.reg]
rax = 0x80000000
rdx = 0xffffffff
rcx = 0xffffffff
rbx = 0x11

[expect.fault]
signal = sigfpe
rip = 0

[expect.reg]
rax = 0x80000000
rdx = 0xffffffff
rcx = 0xffffffff
rbx = 0x11
--------
idiv ecx
mov ebx, 0x22
hlt
