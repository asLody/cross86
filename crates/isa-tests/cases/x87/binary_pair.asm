; Consecutive arithmetic on the same two x87 slots uses the masked-exception
; block-local fast path while preserving the architectural result.

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 64

[init.mem]
0x10000000 = 00 00 00 00 00 00 F0 3F 00 00 00 00 00 00 E0 3F

[expect.mem]
0x10000010 = 00 00 00 00 00 00 F0 3F

--------
fld qword [rdi]
fld qword [rdi + 8]
fadd st1, st0
fsub st1, st0
fstp st0
fstp qword [rdi + 16]
hlt
