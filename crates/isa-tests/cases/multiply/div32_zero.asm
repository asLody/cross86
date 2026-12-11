; Test 32-bit DIV divide-by-zero: #DE must trap before any register writeback.
; Covers: div_rm32 zero-divisor fault path

[init.reg]
rax = 42
rdx = 0
rbx = 0
rflags = 0x8d7

[expect.fault]
signal = sigfpe
rip = 0

[expect.reg]
rax = 42
rdx = 0
rbx = 0
rflags = 0x8d7
--------
div ebx
hlt
