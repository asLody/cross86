[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 9a 99 99 99 99 99 b9 3f 55 55 55 55 55 55 d5 3f 7f 00

[expect.mem]
0x10000040 = 00 00 00 00 00 de dd dd fd 3f
--------
fldcw [rdi + 0x10]
fld qword [rdi]
fadd qword [rdi + 8]
fstp tword [rdi + 0x40]
hlt
