[init.reg]
rax = 0xffffffff
rdx = 2
rbx = 0x100
rcx = 0
rsi = 0x77
r8 = 0xffffffff
r9 = 2
r10 = 0x88
r11 = 0x200

[expect.reg]
rbx = 0x101
r11 = 0x201
--------
add eax, edx
rcl esi, cl
adc ebx, 0
add r8d, r9d
rcr r10d, cl
adc r11d, 0
hlt
