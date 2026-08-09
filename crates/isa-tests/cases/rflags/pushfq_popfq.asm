; Test PUSHFQ: reconstruct RFLAGS and push to stack.
; XOR sets ZF=1, PF=1, CF=0, SF=0, OF=0, AF=0 (impl-defined).
; PUSHFQ pushes the full RFLAGS, POP reads it back.
; Expected: reserved(1)=1, PF(2)=1, ZF(6)=1, IF(9)=1
;         = 0x246

@stack

[init.reg]
rcx = 0
rax = 0

[expect.reg]
rax = 0x246

--------
xor ecx, ecx
pushfq
pop rax
hlt
