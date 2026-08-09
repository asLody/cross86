; Test LAHF and SAHF: read/write status flags via AH.
;
; Phase 1: XOR sets ZF=1, PF=1, CF=0, SF=0, OF=0.
;   LAHF writes AH = SF:ZF:0:AF:0:PF:1:CF = 0:1:0:0:0:1:1:0 = 0x46
;
; Phase 2: MOV AH to 0xD7 = SF:ZF:0:AF:0:PF:1:CF = 1:1:0:1:0:1:1:1
;   SAHF loads flags from AH.
;   LAHF reads them back → AH should be 0xD7.
;
; Final RAX: upper cleared by xor eax, low 16 = AH:AL = 0xD700

[init.reg]
rax = 0

[expect.reg]
rax = 0xD700

--------
xor eax, eax
lahf
; Now AH = 0x46, AL = 0 → rax = 0x4600
mov ah, 0xD7
sahf
lahf
; Now AH = 0xD7 → rax = 0xD700
hlt
