; A failed load must retain its input pointer when base and result coincide.

[profile]
tso_mode = acqrel
precise_faults = true

[init.reg]
rax = 0x10000fff

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000fff = 88

[expect.fault]
signal = sigsegv
address = 0x10001000
rip = 0

[expect.reg]
rax = 0x10000fff

--------
mov rax, [rax]
