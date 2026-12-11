; REP MOVSB source runs off the mapped page: RCX/RSI/RDI must be exact for
; the faulting byte even though the bulk path copies 16-byte chunks.

[profile]
tso_mode = relaxed

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000fd3 = 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f
0x10000fe3 = 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f
0x10000ff3 = 80 81 82 83 84 85 86 87 88 89 8a 8b 8c

[init.reg]
rsi = 0x10000fd3
rdi = 0x10000200
rcx = 0x100

[expect.fault]
signal = sigsegv
address = 0x10001000

[expect.reg]
rsi = 0x10001000
rdi = 0x1000022d
rcx = 0xd3

[expect.mem]
0x10000200 = 60 61 62 63 64 65 66 67 68 69 6a 6b 6c 6d 6e 6f
0x10000210 = 70 71 72 73 74 75 76 77 78 79 7a 7b 7c 7d 7e 7f
0x10000220 = 80 81 82 83 84 85 86 87 88 89 8a 8b 8c
--------
cld
rep movsb
