; Test RET instruction.
; Covers: retnq
;
; Pre-load return address at [RSP], execute RET.
; Verify RSP incremented by 8.

[init.reg]
rsp = 0x10001000
rax = 0x42

[init.map]
0x10000000 = rw, 8192

[init.mem]
; Return address at [RSP] = 0x10001000
0x10001000 = EF BE AD DE 00 00 00 00

[expect.exit]
tag = ret

[expect.reg]
; RET pops 8 bytes → RSP += 8
rsp = 0x10001008
; rax unchanged
rax = 0x42

--------
ret
