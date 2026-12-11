; Covers delayed SHL CL flag reconstruction when the following memory read faults.

[init.reg]
rcx = 1
rdx = 0x8000000000000000
rsi = 0
rflags = 0x202

[expect.fault]
signal = sigsegv
address = 0
rip = 3

[expect.reg]
rcx = 1
rdx = 0
rsi = 0
rflags = 0xa47
--------
shl rdx, cl
cmp byte [rsi], 0
