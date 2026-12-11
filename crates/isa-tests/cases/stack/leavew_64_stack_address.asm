; LEAVE with operand-size override keeps the 64-bit stack-address size in long mode:
; RSP <- RBP, then POP BP (16-bit), so only RBP low 16 bits change.

[init.map]
0x700001000000 = rw, 0x30000

[init.reg]
rsp = 0x700001020000
rbp = 0x700001010f80

[init.mem]
0x700001010f80 = B2 A1

[expect.reg]
rsp = 0x700001010f82
rbp = 0x70000101a1b2

--------
o16 leave
hlt
