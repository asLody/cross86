; Test PUSHFQ preserves TF bit from rflags_system.
; Initialize rflags_system with TF=1 (bit 8) via set_rflags(0x302).
; PUSHFQ should push a value with TF=1.
; Pop into rax and verify TF bit is present.

@stack

[init.reg]
rax = 0
rcx = 0
rflags = 0x302

[expect.reg]
; rax = popped RFLAGS.
; After xor ecx,ecx: ZF=1, PF=1, CF=0, SF=0, OF=0
; System flags from init: TF=1 (bit 8), IF=1 (bit 9)
; Expected: reserved(1) + PF(2) + ZF(6) + TF(8) + IF(9)
;         = 0x346
rax = 0x346

--------
xor ecx, ecx
pushfq
pop rax
hlt
