[init.reg]
rsp = 0x10
rax = 0x42

[expect.fault]
signal = sigsegv
rip = 0

[expect.reg]
rsp = 0x10
rax = 0x42
--------
push rax
