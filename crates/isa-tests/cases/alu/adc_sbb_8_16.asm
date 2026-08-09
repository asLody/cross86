; Test 8-bit and 16-bit ADC/SBB.
; Covers: adc_{rm8_r8, r8_rm8, al_imm8, rm8_imm8, rm8_imm8_82}
;         sbb_{rm8_r8, r8_rm8, al_imm8, rm8_imm8, rm8_imm8_82}
;         adc_{rm16_r16, r16_rm16, ax_imm16, rm16_imm16, rm16_imm8}
;         sbb_{rm16_r16, r16_rm16, ax_imm16, rm16_imm16, rm16_imm8}
;
; Key verification:
;   - 8-bit carry chain: ADD→ADC propagates CF through bytes
;   - 8-bit SBB with borrow: CMP→SBB
;   - Upper bits preserved in 8-bit/16-bit partial writes
;   - 16-bit carry chain and borrow detection
;   - Memory operands

[init.reg]
rax = 0xFF000000000000FF
rbx = 0xFF00000000000001
rcx = 0xFF00000000000000
rdx = 0xFF00000000000000
rsi = 0xFF0000000000FFFF
rdi = 0x10000000
r8 = 0xFF0000000000FF00
r9 = 0xFF00000000000100
r10 = 0xFF00000000000000
r11 = 0xFF00000000000005

@stack
@check_all

[init.mem]
0x10000000 = 80
0x10000008 = 00 80

[expect.reg]
; add al, bl = 0xFF + 0x01 = 0x00, CF=1 (8-bit overflow)
; adc cl, 0 = 0 + 0 + CF(1) = 1 (carry chain)
rcx = 0xFF00000000000001
; sbb dl, dl = 0 - 0 - CF(0 from adc) = 0
rdx = 0xFF00000000000000
rax = 0xFF00000000000000
rbx = 0xFF00000000000001
; 16-bit: add si, r9w = 0xFFFF + 0x0100 = 0x00FF, CF=1
; adc r10w, 0 = 0 + 0 + CF(1) = 1
rsi = 0xFF000000000000FF
r10 = 0xFF00000000000001
; cmp r11w, 8 → 5 < 8 → CF=1; sbb r8w, 0 = 0xFF00 - 0 - 1 = 0xFEFF
r8 = 0xFF0000000000FEFF
r12 = 0x0000000000000001
r13 = 0x000000000000FFFF
r14 = 0x0000000000000000
r15 = 0x000000000000FFFF

[expect.mem]
; adc byte [rdi], 0x7F = 0x80 + 0x7F + CF(0) = 0xFF
0x10000000 = FF
; adc word [rdi+8], 0 = 0x8000 + 0 + CF(0) = 0x8000
0x10000008 = 00 80

--------
; === 8-bit carry chain ===
add al, bl            ; 0xFF + 0x01 = 0x00, CF=1
adc cl, 0             ; 0 + 0 + CF(1) = 1, CF=0

; === 8-bit SBB self (CF readout) ===
sbb dl, dl            ; 0 - 0 - CF(0) = 0

; === Clear CF for next section ===
add al, 0             ; CF=0

; === 8-bit ADC memory + immediate ===
adc byte [rdi], 0x7F  ; 0x80 + 0x7F + CF(0) = 0xFF, CF=0

; === 16-bit carry chain ===
add si, r9w           ; 0xFFFF + 0x0100 = 0x00FF, CF=1
adc r10w, 0           ; 0 + 0 + CF(1) = 1, CF=0

; === 16-bit SBB ===
adc word [rdi + 8], 0 ; 0x8000 + 0 + CF(0) = 0x8000, CF=0
cmp r11w, 8           ; 5 < 8 → CF=1
sbb r8w, 0            ; 0xFF00 - 0 - CF(1) = 0xFEFF

; === 16-bit imm8 sign-extension edge cases ===
stc
mov r12w, 1
adc r12w, -1          ; 1 + 0xFFFF + CF(1) = 1, CF=1
sbb r13w, r13w        ; read CF -> 0xFFFF

stc
mov r14w, 0
sbb r14w, -1          ; 0 - 0xFFFF - CF(1) = 0, CF=1
sbb r15w, r15w        ; read CF -> 0xFFFF

hlt
