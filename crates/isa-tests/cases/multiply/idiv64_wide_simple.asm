[init.reg]
rax = 0
rdx = 1
rbx = 4

[expect.reg]
rax = 0x4000000000000000
rdx = 0
--------
idiv rbx
hlt
