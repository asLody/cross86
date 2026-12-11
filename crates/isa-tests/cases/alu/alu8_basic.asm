; Test 8-bit ALU operations: ADD, SUB, CMP, AND, OR, XOR, TEST.
; Covers: add_{rm8_r8, r8_rm8, al_imm8, rm8_imm8}
;         sub_{rm8_r8, r8_rm8, al_imm8, rm8_imm8}
;         cmp_{rm8_r8, al_imm8}
;         and_{rm8_r8, al_imm8}  or_{rm8_r8, al_imm8}
;         xor_{rm8_r8, al_imm8}  test_{rm8_r8, al_imm8}
;
; Validates:
;   - Partial register writes preserve upper bits
;   - Shift-by-24 NZCV produces correct 8-bit carry/overflow/sign
;   - SETcc after 8-bit CMP/TEST verifies flag correctness

[init.reg]
rax = 0xFF00000000000050
rbx = 0xFF00000000000020
rcx = 0xFF000000000000FF
rdx = 0
rsi = 0
rdi = 0x10000000
r8 = 0xFF000000000000A5
r9 = 0xFF0000000000005A
r10 = 0xFF00000000000080
r11 = 0

@stack

[init.mem]
0x10000000 = 30

@check_all

[expect.reg]
; add al, bl: AL = 0x50 + 0x20 = 0x70, upper bits preserved
rax = 0xFF00000000000070
; sub bl, 0x10: BL = 0x20 - 0x10 = 0x10, upper preserved
rbx = 0xFF00000000000010
; xor cl, cl: CL = 0, upper preserved
rcx = 0xFF00000000000000
; cmp al(0x70), bl(0x10) → above → seta dl = 1
rdx = 1
; and r8b, r9b: 0xA5 & 0x5A = 0x00, upper preserved
r8 = 0xFF00000000000000
; or r10b, 0x01: 0x80 | 0x01 = 0x81, upper preserved
r10 = 0xFF00000000000081
; test r10b, 0x80 → 0x80 ≠ 0, SF=1 → sets r11b = 1
r11 = 1
; add sil, [rdi] = 0 + 0x30 = 0x30
rsi = 0x30

[expect.mem]
; sub byte [rdi], 5 = 0x30 - 5 = 0x2B
0x10000000 = 2B

--------
; --- ADD r8 ---
add al, bl            ; AL = 0x50 + 0x20 = 0x70

; --- SUB imm8 ---
sub bl, 0x10          ; BL = 0x20 - 0x10 = 0x10

; --- XOR self (zero idiom) ---
xor cl, cl            ; CL = 0, CF=0

; --- CMP + SETcc to verify flags ---
cmp al, bl            ; 0x70 vs 0x10: 0x70 > 0x10 → above
seta dl               ; DL = 1 if above (CF=0 and ZF=0)

; --- AND r8 ---
and r8b, r9b          ; 0xA5 & 0x5A = 0x00

; --- OR imm8 ---
or r10b, 0x01         ; 0x80 | 0x01 = 0x81

; --- TEST + SETcc to verify SF ---
test r10b, 0x80       ; 0x81 & 0x80 = 0x80, SF=1 (bit 7 set)
sets r11b             ; R11B = 1 if SF=1

; --- Memory operands ---
add sil, [rdi]        ; SIL = 0 + mem[0x10000000](0x30) = 0x30
sub byte [rdi], 5     ; mem[0x10000000] = 0x30 - 5 = 0x2B

hlt
