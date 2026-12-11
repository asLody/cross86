; Count zero must retain the pre-SHL flags when the following memory read faults.

[init.reg]
rcx = 0
rdx = 0x0123456789abcdef
rsi = 0
rflags = 0x8d7

[expect.fault]
signal = sigsegv
address = 0
rip = 3

[expect.reg]
rcx = 0
rdx = 0x0123456789abcdef
rsi = 0
rflags = 0x8d7
--------
shl rdx, cl
cmp byte [rsi], 0
