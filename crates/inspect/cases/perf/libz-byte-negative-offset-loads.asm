--------
; Reduced from libz.so.1.3.1 adler32_z byte-sum hot path.
; FEX folds negative byte displacements into AArch64 unscaled loads:
;   ldurb wN, [base,#-imm]
; cross86 should not materialize each address as:
;   sub tmp, base,#imm
;   ldrb wN, [tmp]
db 0x0F, 0xB6, 0x47, 0xF5             ; 0x200000: movzx eax, byte [rdi-0xb]
db 0x0F, 0xB6, 0x57, 0xFA             ; 0x200004: movzx edx, byte [rdi-0x6]
db 0x48, 0x01, 0xD0                   ; 0x200008: add rax, rdx
db 0x0F, 0xB6, 0x57, 0xFB             ; 0x20000b: movzx edx, byte [rdi-0x5]
db 0x48, 0x01, 0xD0                   ; 0x20000f: add rax, rdx
db 0xC3                               ; 0x200012: ret
