; Fault recovery under Relaxed TSO mode.

[profile]
tso_mode = relaxed

[init.reg]
rax = 0
rbx = 0x42

[expect.fault]
signal = sigsegv
address = 0
rip = 0

[expect.reg]
rax = 0
rbx = 0x42
--------
mov [rax], rbx
