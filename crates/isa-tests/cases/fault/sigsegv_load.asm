[init.reg]
rax = 0xDEAD
rbx = 0

[expect.fault]
signal = sigsegv
address = 0
rip = 0

[expect.reg]
rax = 0xDEAD
rbx = 0
--------
mov rax, [rbx]
