; Test 8-bit IDIV quotient overflow: -128 / -1 must fault.
; Covers: idiv_rm8 overflow fault path preserving guest flags

[init.reg]
rax = 0x000000000000ff80
rbx = 0x00000000000000ff
rflags = 0x8d7

[expect.fault]
signal = sigfpe
rip = 0

[expect.reg]
rax = 0x000000000000ff80
rbx = 0x00000000000000ff
rflags = 0x8d7
--------
idiv bl
hlt
