; Verify memory INC/DEC publish AF correctly across widths.

[init.map]
0x10000000 = rw, 4096

[init.reg]
rdi = 0x10000000
rsi = 0x10000020

[init.mem]
0x10000000 = 0f
0x10000002 = 10 00
0x10000004 = 0f 00 00 00
0x10000008 = 10 00 00 00 00 00 00 00

[expect.mem]
0x10000000 = 10
0x10000002 = 0f 00
0x10000004 = 10 00 00 00
0x10000008 = 0f 00 00 00 00 00 00 00
0x10000020 = 13 16 13 16

--------
stc
inc byte [rdi]
lahf
mov [rsi + 0], ah

clc
dec word [rdi + 2]
lahf
mov [rsi + 1], ah

stc
inc dword [rdi + 4]
lahf
mov [rsi + 2], ah

clc
dec qword [rdi + 8]
lahf
mov [rsi + 3], ah

hlt
