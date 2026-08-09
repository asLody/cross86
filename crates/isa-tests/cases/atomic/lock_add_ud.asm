[expect.fault]
signal = sigill
rip = 0
--------
lock add rax, rbx
hlt
