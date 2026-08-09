; Count zero retains a preceding CMP's inverted host carry through fault recovery.

[init.reg]
rax = 3
rbx = 5
rcx = 0
rdx = 0x0123456789abcdef
rsi = 0
rflags = 0x202

[expect.fault]
signal = sigsegv
address = 0
rip = 6

[expect.reg]
rax = 3
rbx = 5
rcx = 0
rdx = 0x0123456789abcdef
rsi = 0
rflags = 0x293
--------
cmp rax, rbx
shl rdx, cl
cmp byte [rsi], 0
