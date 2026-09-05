; Publishing word TEST flags must ignore the other bits of its W register.
[init.reg]
rax = 0x10000
rdx = 0
rsp = 0x10001000

[init.map]
0x10000000 = rw, 8192

[expect.reg]
rax = 0x10000
rdx = 1
rflags = 0x246
--------
and eax, 0xffff7fff
test ax, ax
call .target
hlt
.target:
setz dl
hlt
