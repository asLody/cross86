[init.reg]
rsi = 0x10020000
rbx = 0x0123456789abcdef
rcx = 0
rflags = 0x8d7

[expect.fault]
signal = sigsegv
rip = 0

[expect.reg]
rsi = 0x10020000
rbx = 0x0123456789abcdef
rcx = 0
rflags = 0x8d7
--------
shld qword [rsi], rbx, cl
hlt
