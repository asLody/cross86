; Coverage-only case for legacy ENTER/LEAVE widths.
; Covers: enterw_imm16_imm8, enterd_imm16_imm8, leavew, leaved

@guest_mode x86

[expect.exit]
tag = trap

--------
hlt

mov ebp, 0x34567000
enter 8, 0
leave

mov ebp, 0x34568000
o16 enter 4, 0
o16 leave
