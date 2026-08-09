; CL-masked zero-count RCR on memory is still an RMW access for faulting
; purposes. The count no-op must not suppress the read/write permission check.

[init.map]
0x10000000 = r, 4096

[init.mem]
0x10000000 = 34 12

[init.reg]
rsi = 0x10000000
rflags = 0x8d7

[expect.fault]
signal = sigsegv
rip = 5

[expect.reg]
rcx = 0
rsi = 0x10000000
rflags = 0x8d7

[expect.mem]
0x10000000 = 34 12
--------
mov ecx, 0
rcr word [rsi], cl
hlt
