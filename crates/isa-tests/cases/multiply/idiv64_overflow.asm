; Test 64-bit IDIV overflow: INT64_MIN / -1 must fault.
; Covers: idiv_rm64 fast-path overflow guard

[init.reg]
rflags = 0x8d7

[expect.fault]
signal = sigfpe
rip = 0x18

[expect.reg]
rax = 0x8000000000000000
rdx = 0xFFFFFFFFFFFFFFFF
rbx = 0xFFFFFFFFFFFFFFFF
rflags = 0x8d7
--------
mov rdx, -1
mov rax, 0x8000000000000000
mov rbx, -1
idiv rbx
hlt
