; AAM imm8 with imm=0 must raise #DE before modifying AX or flags.
; Covers: aam_imm8 (#DE path)

@guest_mode x86

[init.reg]
rax = 0x0000000012345678
rflags = 0x0000000000000202

[expect.reg]
rax = 0x0000000012345678
rflags = 0x0000000000000202

[expect.fault]
signal = sigfpe
rip = 0

--------
db 0xD4, 0x00
