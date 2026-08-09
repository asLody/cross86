[init.reg]
rax = 0x1234
rbx = 1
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
rbx = 1
rdi = 0x10000000
rflags = 0x246

[expect.mem]
0x10000000 = u64:0x1122334455667788
--------
cmp rax, rax
sub qword [rdi], rbx
