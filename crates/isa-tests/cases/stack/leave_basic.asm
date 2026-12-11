; Test LEAVE instruction: mov rsp, rbp; pop rbp

@stack

[init.reg]
rsp = 0x10001000
rbp = 0x10000F00

[init.mem]
0x10000F00 = 42 00 00 00 00 00 00 00

[expect.reg]
rsp = 0x10000F08
rbp = 0x42

--------
leave
hlt
