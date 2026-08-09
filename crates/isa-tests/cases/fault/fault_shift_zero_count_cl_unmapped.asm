[init.reg]
rsi = 0x10020000
rcx = 0
rflags = 0x8d7

[expect.fault]
signal = sigsegv
rip = 0

[expect.reg]
rsi = 0x10020000
rcx = 0
rflags = 0x8d7
--------
shl qword [rsi], cl
hlt
