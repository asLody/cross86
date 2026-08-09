; A LOCK ADD hitting a read-only page must expose the previous compare's
; flags. On ll/sc hosts the exclusive load succeeds and the exclusive store
; faults, so the retry loop must not have clobbered NZCV by then.
; cmp rax, rax: CF=0 ZF=1 SF=0 OF=0 PF=1 AF=0 -> rflags 0x246.

[init.reg]
rax = 0x1234
rdi = 0x10000000
rflags = 0x202

[init.map]
0x10000000 = r, 4096

[init.mem]
0x10000000 = u64:0x1122334455667788

[expect.fault]
signal = sigsegv
rip = 3

[expect.reg]
rax = 0x1234
rdi = 0x10000000
rflags = 0x246

[expect.mem]
0x10000000 = u64:0x1122334455667788
--------
cmp rax, rax
lock add qword [rdi], rax
