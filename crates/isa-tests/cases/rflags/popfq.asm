; Test POPFQ: pop a known RFLAGS value from stack.
; Push 0x246 (CF=0, PF=1, AF=0, ZF=1, SF=0, IF=1, OF=0, TF=0).
; POPFQ decomposes and terminates the block (Fallthrough exit).

@stack

[init.reg]
rax = 0

[expect.reg]
rsp = 0x10001000
rflags = 0x246

[expect.exit]
tag = state_change

--------
push 0x246
popfq
