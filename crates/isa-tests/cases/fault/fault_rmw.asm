[init.reg]
rax = 0
rbx = 5

[expect.fault]
signal = sigsegv
address = 0
rip = 0

[expect.reg]
rax = 0
rbx = 5
--------
add [rax], rbx
