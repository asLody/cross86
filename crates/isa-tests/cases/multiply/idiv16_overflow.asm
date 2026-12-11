; Test 16-bit IDIV quotient overflow: -32768 / -1 must fault.
; Covers: idiv_rm16 overflow fault path preserving guest flags

[init.reg]
rax = 0x0000000000008000
rdx = 0x000000000000ffff
rbx = 0x000000000000ffff
rflags = 0x8d7

[expect.fault]
signal = sigfpe
rip = 0

[expect.reg]
rax = 0x0000000000008000
rdx = 0x000000000000ffff
rbx = 0x000000000000ffff
rflags = 0x8d7
--------
idiv bx
hlt
