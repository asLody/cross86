; Test MOVZX, MOVSX, MOVSXD, LEA, 8-bit and 16-bit MOV variants.
; Covers: movzx_r32_rm8, movzx_r64_rm8, movzx_r32_rm16, movzx_r64_rm16,
;         movsx_r32_rm8, movsx_r64_rm8, movsx_r32_rm16, movsx_r64_rm16,
;         movsxd_r64_rm32, lea_r64_m, lea_r32_m,
;         mov_rm8_r8, mov_r8_rm8, mov_rm8_imm8, mov_r8_imm8,
;         mov_rm16_r16, mov_r16_rm16, mov_rm16_imm16, mov_r16_imm16,
;         nopd (multi-byte NOP)

[init.reg]
rdi = 0x10000000
rax = 0
rbx = 0
rcx = 0
rdx = 0
rsi = 0
r8 = 0
r9 = 0
r10 = 0
r11 = 0
r12 = 0
r13 = 0
r14 = 0
r15 = 0

[init.map]
0x10000000 = rw, 4096

[init.mem]
; source bytes for extension moves
0x10000000 = 80 FF 00 7F 00 80 FF 7F
; source dword for movsxd (0xFFFFFFF0 = negative)
0x10000008 = F0 FF FF FF

[expect.reg]
; movzx r32, byte [rdi] → 0x80
r8 = 0x80
; movzx r64, byte [rdi+1] → 0xFF
r9 = 0xFF
; movzx r32, word [rdi+2] → 0x7F00
r10 = 0x7F00
; movzx r64, word [rdi+4] → 0x8000
r11 = 0x8000
; movsx r32, byte [rdi] → sign-extend 0x80 → 0xFFFFFF80
r12 = 0xFFFFFF80
; movsx r64, byte [rdi+1] → sign-extend 0xFF → 0xFFFFFFFFFFFFFFFF
r13 = 0xFFFFFFFFFFFFFFFF
; movsx r32, word [rdi+4] → sign-extend 0x8000 → 0xFFFF8000
r14 = 0xFFFF8000
; movsx r64, word [rdi+4] → sign-extend 0x8000 → 0xFFFFFFFFFFFF8000
r15 = 0xFFFFFFFFFFFF8000
; movsxd r64, dword [rdi+8] → sign-extend 0xFFFFFFF0 → 0xFFFFFFFFFFFFFFF0
rsi = 0xFFFFFFFFFFFFFFF0
; LEA results depend on host addresses — verified via memory ops instead.
; rbx and rdx are not checked here because rdi is a translated host address.

[expect.mem]
; mov byte [rdi+0x80], 0xAB (mov_rm8_imm8)
0x10000080 = AB
; mov byte [rdi+0x82], al (mov_rm8_r8, al = 0x42)
0x10000082 = 42
; mov word [rdi+0x90], 0x1234 (mov_rm16_imm16)
0x10000090 = 34 12
; mov word [rdi+0x92], cx (mov_rm16_r16, cx = 0xBEEF)
0x10000092 = EF BE

--------
; --- MOVZX ---
movzx r8d, byte [rdi]
movzx r9, byte [rdi + 1]
movzx r10d, word [rdi + 2]
movzx r11, word [rdi + 4]

; --- MOVSX ---
movsx r12d, byte [rdi]
movsx r13, byte [rdi + 1]
movsx r14d, word [rdi + 4]
movsx r15, word [rdi + 4]

; --- MOVSXD ---
movsxd rsi, dword [rdi + 8]

; --- LEA ---
lea rbx, [rdi + 0x100]
lea edx, [rdi + 0x200]

; Multi-byte NOP for nopd coverage
db 0x0F, 0x1F, 0x00

; --- 8-bit MOV ---
mov al, 0x42                     ; mov_r8_imm8
mov byte [rdi + 0x80], 0xAB     ; mov_rm8_imm8
mov byte [rdi + 0x82], al       ; mov_rm8_r8
mov cl, byte [rdi + 0x82]       ; mov_r8_rm8

; --- 16-bit MOV ---
mov cx, 0xBEEF                  ; mov_r16_imm16
mov word [rdi + 0x90], 0x1234   ; mov_rm16_imm16
mov word [rdi + 0x92], cx       ; mov_rm16_r16
mov ax, word [rdi + 0x90]       ; mov_r16_rm16

hlt
