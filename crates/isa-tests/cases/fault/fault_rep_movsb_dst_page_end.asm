; REP MOVSB destination runs off the mapped page: the faulting chunk must not
; have advanced RCX/RSI/RDI past the last fully copied byte.

[profile]
tso_mode = relaxed

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000103 = c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf
0x10000113 = d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df
0x10000123 = e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 ea eb ec ed ee ef
0x10000133 = f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 fa fb fc fd fe ff

[init.reg]
rsi = 0x10000103
rdi = 0x10000fe0
rcx = 64

[expect.fault]
signal = sigsegv
address = 0x10001000

[expect.reg]
rsi = 0x10000123
rdi = 0x10001000
rcx = 32

[expect.mem]
0x10000fe0 = c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 ca cb cc cd ce cf
0x10000ff0 = d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 da db dc dd de df
--------
cld
rep movsb
