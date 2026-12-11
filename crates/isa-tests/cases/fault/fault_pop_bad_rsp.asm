[init.reg]
rsp = 0x10
rax = 0xDEAD

[expect.fault]
signal = sigsegv
rip = 0

[expect.reg]
rsp = 0x10
rax = 0xDEAD
--------
pop rax
