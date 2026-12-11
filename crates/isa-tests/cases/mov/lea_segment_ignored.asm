; LEA computes an effective offset and ignores segment overrides.

[init.reg]
rdi = 0x12340000
rsi = 3
fs_base = 0x0000111122223333
gs_base = 0x0000444455556666

[expect.reg]
rax = 0x1234004c
rbx = 0x1234004c
rdi = 0x12340000
rsi = 3
fs_base = 0x0000111122223333
gs_base = 0x0000444455556666

--------
lea rax, [fs:rdi + rsi * 4 + 0x40]
lea rbx, [gs:rdi + rsi * 4 + 0x40]
hlt
