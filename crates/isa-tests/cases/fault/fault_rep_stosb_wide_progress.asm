; CMP flags depend on the destination before the repeated stores advance it.

[init.map]
0x10000000 = rw, 4096

[init.reg]
rax = 0x123456789abcdea5
rdi = 0x10000ff0
rcx = 33

[expect.fault]
signal = sigsegv
address = 0x10001000

[expect.reg]
rax = 0x123456789abcdea5
rdi = 0x10001000
rcx = 17
rflags = 0x297

[expect.mem]
0x10000ff0 = a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5
--------
cmp edi, 0x10000ff1
rep stosb
