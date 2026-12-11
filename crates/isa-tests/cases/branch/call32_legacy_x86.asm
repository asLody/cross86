; Test CALL rel32 in 32-bit guest mode.
; Covers: call_rel32_32

@guest_mode x86
@stack

[init.reg]
rip = 0x4000
rsp = 0x10001000

[expect.reg]
rip = 0x4006
rsp = 0x10000FFC

[expect.mem]
0x10000FFC = 05 40 00 00

--------
call .target32
hlt

.target32:
hlt
