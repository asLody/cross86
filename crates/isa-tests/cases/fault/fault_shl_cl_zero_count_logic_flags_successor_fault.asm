; Count zero retains delayed logic flags when the following memory read faults.

[init.reg]
rax = 0x8000000000000000
rbx = 0
rcx = 0
rdx = 0x0123456789abcdef
rsi = 0
rflags = 0x202

[expect.fault]
signal = sigsegv
address = 0
rip = 6

[expect.reg]
rax = 0x8000000000000000
rbx = 0
rcx = 0
rdx = 0x0123456789abcdef
rsi = 0
rflags = 0x286
--------
or rax, rbx
shl rdx, cl
cmp byte [rsi], 0
