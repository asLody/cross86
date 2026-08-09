[init.reg]
rax = 10
rbx = 1
rcx = 0
rdx = 0xFFFFFFFFFFFFFFFF
rdi = 0x10000000

[init.map]
0x10000000 = rw, 256

[init.mem]
0x10000000 = 05 00 00 00 00 00 00 00

[expect.reg]
rax = 11
rbx = 0
rcx = 1
rdx = 0xFFFFFFFFFFFFFFFE

[expect.mem]
0x10000000 = 06 00 00 00 00 00 00 00
--------
inc rax
dec rbx
inc rcx
dec rdx
inc qword [rdi]
hlt
