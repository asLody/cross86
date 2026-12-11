; 16-bit far RET must not advance ESP before the fault/unsupported far-control-flow
; exit path is taken.
; Covers: retfw_imm16

@guest_mode x86

[init.reg]
rip = 0x4000
rsp = 0x10001000

[init.map]
0x10000000 = rw, 4096

[expect.fault]
signal = sigsegv
rip = 0

[expect.reg]
rsp = 0x0000000010001000

--------
o16 retf 8
hlt
