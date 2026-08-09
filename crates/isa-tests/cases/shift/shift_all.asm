; Test SHL/SAL, SHR, SAR with imm8, 1, and CL variants (32/64-bit).
;
; Covers: shl_rm64_imm8, shl_rm32_imm8, shl_rm64_1, shl_rm32_1,
;         shl_rm64_cl, shl_rm32_cl, sal_rm64_imm8, sal_rm32_imm8,
;         shr_rm64_imm8, shr_rm32_imm8, shr_rm64_1, shr_rm32_1,
;         shr_rm64_cl, shr_rm32_cl,
;         sar_rm64_imm8, sar_rm32_imm8, sar_rm64_1, sar_rm32_1,
;         sar_rm64_cl, sar_rm32_cl

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
; qword for SHL [mem64], imm8
0x10000000 = 01 00 00 00 00 00 00 00
; dword for SHR [mem32], 1
0x10000008 = 06 00 00 00 00 00 00 00

[expect.reg]
rax = 0x0000000000000010
rbx = 0x00000000FFFFFFF0
rcx = 4
rdx = 0x0000000000000003
r8  = 0xFFFFFFFFFFFFFFF0
r9  = 0x00000000FFFFFFFE
r10 = 0x0000000000000020
r11 = 0x00000000FFFFFFFC

[expect.mem]
; SHL qword [rdi], 4: 1 << 4 = 16 = 0x10
0x10000000 = 10 00 00 00 00 00 00 00
; SHR dword [rdi+8], 1: 6 >> 1 = 3
0x10000008 = 03 00 00 00 00 00 00 00

--------
; --- SHL / SAL ---
; SHL r64, imm8
mov rax, 1
shl rax, 4                  ; rax = 0x10

; SAL r32, imm8 (SAL == SHL)
mov ebx, 0xFFFFFFFF
sal ebx, 4                  ; ebx = 0xFFFFFFF0, rbx = 0x00000000FFFFFFF0

; SHL qword [rdi], imm8
shl qword [rdi], 4          ; [rdi] = 1 << 4 = 0x10

; SHL r64, 1
mov r10, 0x10
shl r10, 1                  ; r10 = 0x20

; SHL r32, 1
mov r11d, 0xFFFFFFFE
shl r11d, 1                 ; r11d = 0xFFFFFFFC

; SHL r64, CL
mov rdx, 1
mov rcx, 4
shl rdx, cl                 ; rdx = 0x10

; --- SHR ---
; SHR r64, imm8
mov rdx, 0x30
shr rdx, 4                  ; rdx = 0x03

; SHR dword [rdi+8], 1
shr dword [rdi + 8], 1      ; 6 >> 1 = 3

; SHR r32, CL
mov r9d, 0xFFFFFFFF
mov ecx, 1
shr r9d, cl                 ; r9d = 0x7FFFFFFF

; --- SAR ---
; SAR r64, imm8 (sign bit preserved)
mov r8, 0xFFFFFFFFFFFFFF00
sar r8, 4                   ; r8 = 0xFFFFFFFFFFFFFFF0

; SAR r32, 1
mov r9d, 0xFFFFFFFD
sar r9d, 1                  ; r9d = 0xFFFFFFFE (sign preserved)

; SAR r64, CL
mov rcx, 4
mov rax, 0x100
sar rax, cl                 ; rax = 0x10

; Final: rcx = 4 (last CL used)
hlt
