; REPE CMPSB fault must restore EFLAGS to the state before the instruction.
; The first iteration succeeds, the second faults on an unmapped page.

[init.map]
0x10000000 = rw, 65536
0x10020000 = rw, 65536

[init.mem]
0x1000ffff = aa
0x1002ffff = aa

[init.reg]
rsi = 0x1000ffff
rdi = 0x1002ffff
rcx = 2
rflags = 0x8d7

[expect.fault]
rip = 0

[expect.reg]
rcx = 1
rflags = 0x8d7
--------
repe cmpsb
hlt
