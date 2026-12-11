; A faulting SUB-to-memory must expose the previous SUB-to-memory's flags
; without a checkpoint: NZCV recovers through the result-based sub recipe
; (minuend recomputed as result + subtrahend), PF/AF through theirs.
; 0x100 - 1 = 0xff: CF=0 ZF=0 SF=0 OF=0 PF=1 AF=1.

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000100 = 00 01 00 00

[init.reg]
rax = 0x10000100
rbx = 0
rflags = 0x202

[expect.fault]
signal = sigsegv
address = 0
rip = 3

[expect.reg]
rax = 0x10000100
rbx = 0
rflags = 0x216

[expect.mem]
0x10000100 = ff 00 00 00
--------
sub dword [rax], 1
sub dword [rbx], 1
