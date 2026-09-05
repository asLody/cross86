; The same load first succeeds aligned, then unaligned, then faults.

[profile]
tso_mode = acqrel
precise_faults = true

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 0f 00 00 10 00 00 00 00

[init.reg]
rax = 0x10000000
rbx = 0x1122334455667788
rflags = 0xa47

[expect.fault]
signal = sigsegv
address = 0
rip = 0

[expect.reg]
rax = 0
rbx = 0x1122334455667788
rflags = 0xa47
--------
again:
mov rax, [rax]
jmp again
