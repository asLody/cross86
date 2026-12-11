; Test 32-bit IDIV divide-by-zero: #DE must trap before any register writeback.
; Covers: idiv_rm32 zero-divisor fault path

[init.reg]
rax = 42
rdx = 0xFFFFFFFF
rcx = 0
rflags = 0x8d7

[expect.fault]
signal = sigfpe
rip = 0

[expect.reg]
rax = 42
rcx = 0
rflags = 0x8d7
--------
idiv ecx
hlt
