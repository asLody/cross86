[expect.fault]
signal = sigill
rip = 0
--------
lock xadd rax, rbx
hlt
