[init.reg]
rax = 0
rbx = 0x42
rdi = 0x10000000

[init.mem]
0x10000000 = u64:0xFFFFFFFFFFFFFFFF

@fault sigsegv
@check_all

[expect.mem]
0x10000000 = u64:0xFFFFFFFFFFFFFFFF
--------
mov [rax], rbx
