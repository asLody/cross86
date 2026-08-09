; Test ENTER imm16, 0: push rbp; mov rbp, rsp; sub rsp, size
; RSP = 0x10001000 - 8 (push rbp) - 16 (local) = 0x10000FE8
; RBP = 0x10001000 - 8 = 0x10000FF8

@stack

[init.reg]
rsp = 0x10001000
rbp = 0x1234

[expect.reg]
rsp = 0x10000FE8
rbp = 0x10000FF8

[expect.mem]
; pushed old RBP at 0x10000FF8
0x10000FF8 = u64:0x1234

--------
enter 16, 0
hlt
