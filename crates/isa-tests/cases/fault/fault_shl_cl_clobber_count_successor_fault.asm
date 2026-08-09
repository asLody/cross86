; A later RCX write must flush nonzero-count SHL flags before a fault.

[init.reg]
rax = 0x42
rcx = 1
rdx = 0x8000000000000000
r8 = 2
rsi = 0
rflags = 0x202

[expect.fault]
signal = sigsegv
address = 0
rip = 6

[expect.reg]
rax = 0x42
rcx = 2
rdx = 0
r8 = 2
rsi = 0
rflags = 0xa47
--------
shl rdx, cl
mov rcx, r8
mov [rsi], rax
