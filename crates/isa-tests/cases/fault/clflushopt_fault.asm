[init.reg]
rdi = 0x700000003000
rflags = 0x202

[expect.fault]
signal = sigsegv
address = 0x700000003000
rip = 0

[expect.reg]
rdi = 0x700000003000
rflags = 0x202

--------
clflushopt [rdi]
