[init.reg]
rdi = 0x10000008

[init.map]
0x10000000 = rw, 4096

[expect.fault]
signal = sigsegv
trap = gp
error_code = 0
rip = 0

--------
lock cmpxchg16b [rdi]
hlt
