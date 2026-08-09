; REP MOVSQ with an 8-byte-aligned (but not 16-byte-aligned) source that ends
; exactly at a page boundary. RSI mod 4096 = 4088 (≡8 mod 16): the bulk path's
; 16-byte stride would over-run the source page by 8 bytes. Correct x86 semantics
; copy the qword at 4088, then fault on the read at 4096 with RSI/RDI advanced
; one qword and RCX decremented. Runs under the default (AcqRel) TSO mode.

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
