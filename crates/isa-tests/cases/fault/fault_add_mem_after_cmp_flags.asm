; A faulting ADD-to-memory right after CMP must expose the CMP's flags without
; a checkpoint: NZCV stays live through the ADD's deferred flag writes and
; PF/AF recover from their register recipes.
; 1 - 2 = -1: CF=1 ZF=0 SF=1 OF=0 PF=1 AF=1.

[init.reg]
rbx = 1
rcx = 2
rdx = 0
rflags = 0x202

[expect.fault]
signal = sigsegv
address = 0
rip = 3

[expect.reg]
rbx = 1
rcx = 2
rdx = 0
rflags = 0x297
--------
cmp rbx, rcx
add dword [rdx], 1
