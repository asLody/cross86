[init.reg]
rax = 0x42
rbx = 0

[expect.fault]
signal = sigsegv
address = 0
rip = 0

[expect.reg]
rax = 0x42
rbx = 0
--------
add rax, [rbx]
