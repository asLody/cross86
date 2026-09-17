; Recovery must retain the frame pointer after a cross-page failed load.

[profile]
tso_mode = acqrel
precise_faults = true

[init.reg]
rax = 0x1122334455667788
rbp = 0x1000122f

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000fff = 88

[expect.fault]
signal = sigsegv
address = 0x10001000
rip = 0

[expect.reg]
rax = 0x1122334455667788
rbp = 0x1000122f

--------
mov rax, [rbp - 0x230]
