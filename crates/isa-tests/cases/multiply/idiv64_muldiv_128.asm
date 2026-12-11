[init.reg]
rax = 0x100000003
rcx = 0x1000000007
rbx = 0x10000

[expect.reg]
rax = 0x10000000370000
rdx = 0x15
--------
imul rcx
idiv rbx
hlt
