; Fused `leave; ret` where RBP = page_end - 8: the saved-RBP slot [rbp] is the
; last qword of a mapped page while the return-address slot [rbp+8] is the first
; qword of the next, unmapped page. x86 retires `leave`'s `pop rbp` (RBP=[rbp],
; RSP=rbp+8) and only the `ret` pop faults. The fused lowering must reproduce
; that split-retirement state (RSP=rbp+8, RBP=[old rbp]), not deliver RSP=rbp.

[init.reg]
rbp = 0x10ff8
rsp = 0x10ff8

[init.map]
0x10000 = rw, 4096
0x11000 = -, 4096

[init.mem]
0x10ff8 = u64:0x1122334455667788

[expect.fault]
signal = sigsegv
address = 0x11000
rip = 1

[expect.reg]
rsp = 0x11000
rbp = 0x1122334455667788
--------
leave
ret
