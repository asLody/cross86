[profile]
tso_mode = relaxed

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000fff = 80

[init.reg]
rdi = 0x10000fff
rax = 0x1122334455667788

[expect.fault]
signal = sigsegv
address = 0x10001000
rip = 4

[expect.reg]
rdi = 0x10000fff
rax = 0x1122334455667788
r8 = 0xffffff80

--------
movsx r8d, byte [rdi]
movsx eax, word [rdi]
hlt
