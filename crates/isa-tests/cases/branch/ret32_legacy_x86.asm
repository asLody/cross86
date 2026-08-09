; Test RETN imm16 with 32-bit operand size in 32-bit guest mode.
; Covers: retnd, retnd_imm16

@guest_mode x86
@stack
@exit ret

[init.reg]
rsp = 0x10001000

[init.mem]
0x10001000 = 78 56 34 12 11 11 11 11 22 22 22 22

[expect.reg]
rsp = 0x1000100C

--------
ret 8
ret
