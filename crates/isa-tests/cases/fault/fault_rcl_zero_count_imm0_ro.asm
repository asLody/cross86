; Zero-count RCL on memory must still perform the architectural RMW access
; checks. A read-only mapping therefore faults even though the effective count
; is zero and the value/flags would otherwise be preserved.

[init.map]
0x10000000 = r, 4096

[init.mem]
0x10000000 = 81

[init.reg]
rsi = 0x10000000
rflags = 0x8d7

[expect.fault]
signal = sigsegv
rip = 0

[expect.reg]
rsi = 0x10000000
rflags = 0x8d7

[expect.mem]
0x10000000 = 81
--------
rcl byte [rsi], 0
hlt
