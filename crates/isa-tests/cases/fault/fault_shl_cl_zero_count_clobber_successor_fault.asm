; A later RCX write must flush delayed zero-count SHL flags before a fault.

[init.reg]
rax = 0x8000000000000000
rbx = 0
rcx = 0
rdx = 0x0123456789abcdef
r8 = 1
rsi = 0
rflags = 0x202

[expect.fault]
signal = sigsegv
address = 0
rip = 9

[expect.reg]
rax = 0x8000000000000000
rbx = 0
rcx = 1
rdx = 0x0123456789abcdef
r8 = 1
rsi = 0
rflags = 0x286
--------
or rax, rbx
shl rdx, cl
mov rcx, r8
mov [rsi], rax
