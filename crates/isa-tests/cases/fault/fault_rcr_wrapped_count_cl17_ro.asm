; Wrapped-count RCR by CL on memory still performs the architectural RMW
; access checks. A read-only mapping therefore faults even though the reduced
; count is zero.

[init.map]
0x10000000 = r, 4096

[init.mem]
0x10000000 = 34 12

[init.reg]
rsi = 0x10000000
rcx = 17
rflags = 0x8d7

[expect.fault]
signal = sigsegv
rip = 0

[expect.reg]
rsi = 0x10000000
rcx = 17
rflags = 0x8d7

[expect.mem]
0x10000000 = 34 12
--------
rcr word [rsi], cl
hlt
