; Forward and backward RIP-relative loads share addresses, not loaded values.

[profile]
tso_mode = acqrel
precise_faults = true

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000001 = 44 33 22 11 88 77 66 55 cc bb aa 99

[expect.reg]
rax = 0x11223344
rbx = 0x55667788
rcx = 0x99aabbcc
rdx = 0x11223344

--------
org 0x200000
db 0x8b, 0x05
dd 0x10000001 - ($ + 4)
db 0x8b, 0x1d
dd 0x10000005 - ($ + 4)
db 0x8b, 0x0d
dd 0x10000009 - ($ + 4)
db 0x8b, 0x15
dd 0x10000001 - ($ + 4)
hlt
