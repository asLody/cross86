; Test RETN imm16 with 16-bit operand size in 32-bit guest mode.
; Covers: retnw, retnw_imm16

@guest_mode x86
@stack
@exit ret

[init.reg]
rsp = 0x10001000

[init.mem]
0x10001000 = 56 34 11 11 22 22

[expect.reg]
rsp = 0x10001006

--------
o16 ret 4
o16 ret
