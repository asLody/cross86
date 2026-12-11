; Test ROL and ROR with imm8, 1, and CL variants (32/64-bit).
;
; Covers: rol_rm64_imm8, rol_rm32_imm8, rol_rm64_1, rol_rm32_1,
;         rol_rm64_cl, rol_rm32_cl,
;         ror_rm64_imm8, ror_rm32_imm8, ror_rm64_1, ror_rm32_1,
;         ror_rm64_cl, ror_rm32_cl

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 01 00 00 00 00 00 00 80
0x10000008 = 01 00 00 00 00 00 00 00

[expect.reg]
rax = 0x0000000000000003
rbx = 0x0000000000000003
rcx = 1
rdx = 0x0000000000000001
r8  = 0x8000000000000001
r9  = 0x0000000080000000
r10 = 0x0000000000000810
r11 = 0x0000000040000000

[expect.mem]
; ROL qword [rdi], 4: 0x8000000000000001 → 0x0000000000000018
0x10000000 = 18 00 00 00 00 00 00 00
; ROR dword [rdi+8], 1: 0x00000001 → 0x80000000
0x10000008 = 00 00 00 80 00 00 00 00

--------
; --- ROL ---
mov rbx, 0x8000000000000001
rol rbx, 1                   ; [rol_rm64_1] rbx = 0x03

mov eax, 0x80000001
rol eax, 1                   ; [rol_rm32_1] eax = 0x03

rol qword [rdi], 4           ; [rol_rm64_imm8 mem]

mov r10, 0x81
rol r10, 4                   ; [rol_rm64_imm8 reg] r10 = 0x810

mov eax, 0xC0000000
rol eax, 2                   ; [rol_rm32_imm8] eax = 0x03

mov rdx, 0x8000000000000000
mov ecx, 4
rol rdx, cl                  ; [rol_rm64_cl] rdx = 0x08

mov r11d, 0x80000001
rol r11d, cl                 ; [rol_rm32_cl] cl=4, r11d = 0x18

; --- ROR ---
mov r8, 1
ror r8, 1                    ; [ror_rm64_1] r8 = 0x8000000000000000

mov r9d, 1
ror r9d, 1                   ; [ror_rm32_1] r9d = 0x80000000

mov rdx, 0x10
ror rdx, 4                   ; [ror_rm64_imm8] rdx = 0x01

mov eax, 0x30
ror eax, 4                   ; [ror_rm32_imm8] eax = 0x03

ror dword [rdi + 8], 1       ; [ror_rm32_1 mem] 0x01 → 0x80000000

mov ecx, 1
mov r8, 3
ror r8, cl                   ; [ror_rm64_cl] 0x03 ror 1 = 0x8000000000000001

mov r11d, 0x80000000
ror r11d, cl                 ; [ror_rm32_cl] 0x80000000 ror 1 = 0x40000000

hlt
