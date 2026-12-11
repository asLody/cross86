; The second address is derived from the first, but its fault state is distinct.

[profile]
tso_mode = acqrel
precise_faults = true

[init.reg]
rcx = 0x12345678

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000ff8 = 88 77 66 55 44 33 22 11

[expect.fault]
signal = sigsegv
address = 0x10001000
rip = 7

[expect.reg]
rax = 0x1122334455667788
rcx = 0x12345678

--------
org 0x200000
db 0x48, 0x8b, 0x05
dd 0x10000ff8 - ($ + 4)
db 0x48, 0x8b, 0x0d
dd 0x10001000 - ($ + 4)
