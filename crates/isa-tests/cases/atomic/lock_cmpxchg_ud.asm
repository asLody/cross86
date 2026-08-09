[expect.fault]
signal = sigill
rip = 0
--------
lock cmpxchg rax, rbx
hlt
