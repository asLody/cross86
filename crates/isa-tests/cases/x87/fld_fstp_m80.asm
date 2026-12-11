; Extended-precision memory values retain all 80 bits across an x87 push/pop.
; Covers: fld_m80fp, fstp_m80fp

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 64

[init.mem]
0x10000000 = 00 00 00 00 00 00 00 80 FF 3F

[expect.mem]
0x10000010 = 00 00 00 00 00 00 00 80 FF 3F

--------
fld tword [rdi]
fstp tword [rdi + 16]
hlt
