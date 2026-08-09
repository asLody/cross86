; Fault recovery under Barriered TSO mode.

[profile]
tso_mode = barriered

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
