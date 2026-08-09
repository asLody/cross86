[init.reg]
rax = 0x1122334455667788
rbx = 0x10000000
fp_status = 0xa55a

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = ff ff ff ff

[expect.reg]
rax = 0x112233445566255a
rbx = 0x10000000
fp_status = 0xa55a

[expect.mem]
0x10000000 = 5a 25 5a 25
--------
fnop
fnstsw ax
fnstsw [rbx]
fstsw [rbx + 2]
hlt
