; An indexed load keeps its old result when its cold access faults.

[profile]
tso_mode = acqrel
precise_faults = true

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 0f 00
0x1000000f = 00 10

[init.reg]
rax = 0
rbx = 0x10000000
rflags = 0xa47

[expect.fault]
signal = sigsegv
address = 0x10001000
rip = 0

[expect.reg]
rax = 0x1000
rbx = 0x10000000
rflags = 0xa47
--------
again:
movzx eax, word [rbx+rax]
jmp again
