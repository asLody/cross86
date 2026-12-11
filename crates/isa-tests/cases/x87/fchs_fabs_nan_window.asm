[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 00 00 00 00 00 00 f8 7f 00 00 00 00 00 00 f8 ff

[expect.mem]
0x10000040 = 00 00 00 00 00 00 00 c0 ff ff
0x10000050 = 00 00 00 00 00 00 00 c0 ff 7f
--------
fld1
fld qword [rdi]
fchs
fxch st1
fstp st0
fstp tword [rdi + 0x40]
fld1
fld qword [rdi + 8]
fabs
fxch st1
fstp st0
fstp tword [rdi + 0x50]
hlt
