[init.reg]
rax = 5
rbx = 3
rdx = 0
rflags = 0x202

[expect.fault]
signal = sigsegv
address = 0
rip = 3

[expect.reg]
rax = 8
rdx = 0
rflags = 0x202
--------
add rax, rbx
mov [rdx], rax
