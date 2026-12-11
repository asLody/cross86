; Test 32-bit IDIV quotient overflow: INT32_MIN / -1 must fault.
; Covers: idiv_rm32 overflow fault path

[init.reg]
rflags = 0x8d7

[expect.fault]
signal = sigfpe
rip = 0x10

[expect.reg]
rax = 0x0000000080000000
rdx = 0x00000000FFFFFFFF
r8  = 0x00000000FFFFFFFF
rflags = 0x8d7
--------
mov edx, 0xFFFFFFFF
mov eax, 0x80000000
mov r8d, -1
idiv r8d
hlt
