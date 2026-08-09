; REP MOVSQ page-straddle fault precision under Barriered TSO mode (plain
; ldp/stp bulk body with boundary dmb). See rep_movsq_page_straddle.asm.

[profile]
tso_mode = barriered

[init.map]
0x10000000 = rw, 4096
0x10010000 = rw, 4096

[init.mem]
0x10000ff8 = 88 77 66 55 44 33 22 11

[init.reg]
rsi = 0x10000ff8
rdi = 0x10010000
rcx = 2

[expect.fault]
signal = sigsegv
address = 0x10001000

[expect.reg]
rsi = 0x10001000
rdi = 0x10010008
rcx = 1

[expect.mem]
0x10010000 = 88 77 66 55 44 33 22 11
--------
cld
rep movsq
