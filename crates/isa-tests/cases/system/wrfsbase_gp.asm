; WRFSBASE r64 must raise #GP on a non-canonical address and leave state unchanged.

[init.reg]
rax = 0x1000000000000000
fs_base = 0x0000123456789abc
rflags = 0x8d7

[expect.fault]
signal = sigsegv
rip = 0

[expect.reg]
rax = 0x1000000000000000
fs_base = 0x0000123456789abc
rflags = 0x8d7

--------
wrfsbase rax
hlt
