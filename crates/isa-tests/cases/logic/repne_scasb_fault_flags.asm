; REPNE SCASB fault must restore EFLAGS to the state before the instruction.
; The first iteration succeeds (ZF=0), the second faults on an unmapped page.

[init.map]
0x10040000 = rw, 65536

[init.mem]
0x1004ffff = 41

[init.reg]
rax = 0x42
rdi = 0x1004ffff
rcx = 2
rflags = 0x8d7

[expect.fault]
rip = 0

[expect.reg]
rcx = 1
rflags = 0x8d7
--------
repne scasb
hlt
