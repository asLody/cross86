; Test RET instruction.
; Covers: retnq
;
; The return target is a real executable address pushed at runtime so the ret
; transfer lands on an instruction instead of unmapped memory: a popped target
; that cannot be fetched is delivered as a fault at the RET boundary and
; restores RSP, which would hide the stack adjustment under test.

[init.reg]
rsp = 0x10001000

[init.map]
0x10000000 = rw, 8192

[expect.reg]
; push rax (-8), ret pops 8: RSP is restored
rsp = 0x10001000

--------
    lea rax, [rel .returned]
    push rax
    ret
.returned:
    hlt
