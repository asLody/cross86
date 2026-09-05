; A load may reuse its address input, but a fault must preserve that input.
[init.reg]
rax = 1
rdi = 8

[expect.fault]
signal = sigsegv
address = 16

[expect.reg]
rax = 1
rdi = 8
--------
mov rax, [rdi + rax*8]
hlt
