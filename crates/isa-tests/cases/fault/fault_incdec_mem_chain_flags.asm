; A faulting DEC-to-memory must expose the previous INC-to-memory's flags,
; including the carry INC preserved from the earlier CMP, without either
; instruction checkpointing entry flags.
; cmp 1,2 sets CF=1; 0x0f + 1 = 0x10: ZF=0 SF=0 OF=0 PF=0 AF=1, CF stays 1.

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000100 = 0f 00 00 00

[init.reg]
rax = 0x10000100
rbx = 1
rcx = 2
rdx = 0
rflags = 0x202

[expect.fault]
signal = sigsegv
address = 0
rip = 5

[expect.reg]
rax = 0x10000100
rdx = 0
rflags = 0x213

[expect.mem]
0x10000100 = 10 00 00 00
--------
cmp rbx, rcx
inc dword [rax]
dec dword [rdx]
