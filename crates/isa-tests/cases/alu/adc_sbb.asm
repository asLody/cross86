; Test ADC (Add with Carry) and SBB (Subtract with Borrow).
; Covers: adc_{rm64_r64, r64_rm64, rax_imm32, rm64_imm8, rm32_imm8}
;         sbb_{rm64_r64, rax_imm32, rm32_imm8}
;
; Key verification targets:
;   - Carry chain across ADD → ADC (128-bit add)
;   - CMP → SBB carry propagation
;   - SBB same-register idiom for CF=0 and CF=1, including PF/AF/CF readout
;   - Carry polarity fixup when transitioning ADD-class ↔ SUB-class
;   - 32-bit carry chain (ADD → ADC, CMP → SBB)
;   - Memory operands with carry input
;   - imm -1/0 zero-register fold paths: full flag readout (AF demanded) and
;     CF chain integrity across the folded op (AF dead)

[init.reg]
rax = 0xFFFFFFFFFFFFFFFF
rbx = 0
rcx = 1
rdx = 0
rsi = 0
rdi = 0x10000000
r8 = 10
r9 = 3
r10 = 0xFFFFFFFF
r11 = 0
r12 = 0x100
r13 = 5
r14 = 0x123456789abcdef0
r15 = 0

@stack
@check_all

[init.mem]
0x10000000 = u64:7
0x10000008 = u64:0x100

[expect.reg]
rax = 0
rdx = 1
r8 = 106
r10 = 0
r11 = 1
r12 = 0xFF
r13 = 12
r14 = 0xFFFFFFFFFFFFFFFF
r15 = 1

[expect.mem]
0x10000008 = u64:0x106
0x10000010 = 97 01 01
0x10000018 = 06 00 00 00 05 00 00 00
0x10000020 = 17 17
0x10000024 = 04 00 00 00
0x10000028 = 13
0x1000002c = 05 00 00 00
0x10000030 = 17
0x10000038 = u64:10
0x10000040 = 17
0x10000048 = u64:9
0x10000050 = 17
0x10000058 = 00 01 00 00
0x10000060 = 06
0x10000068 = ff ff ff ff
0x1000006c = 01
0x10000070 = u64:0xFFFFFFFFFFFFFFFF
0x10000078 = 03 00 00 00

--------
; === 128-bit addition: (RDX:RAX) += (RBX:RCX) = (0:1) ===
add rax, rcx          ; RAX = 0xFFFF...FF + 1 = 0, CF=1
adc rdx, rbx          ; RDX = 0 + 0 + CF(1) = 1, CF=0

; === ADC immediate (rax short form), CF=0 from above ===
adc rax, 0x42         ; RAX = 0 + 0x42 + 0 = 0x42, CF=0

; === SBB self — classic CF readout idiom ===
sbb rsi, rsi          ; RSI = 0 - 0 - CF(0) = 0, CF=0

; === CMP sets CF, SBB consumes it ===
cmp rbx, 1            ; 0 < 1 → CF=1
sbb r8, r9            ; R8 = 10 - 3 - CF(1) = 6, CF=0

; === ADC after SBB — forces carry polarity fixup ===
adc r8, 100           ; R8 = 6 + 100 + CF(0) = 106, CF=0

; === 32-bit carry chain ===
add r10d, 1           ; R10d = 0xFFFFFFFF + 1 = 0 (wrap), CF=1
adc r11d, 0           ; R11d = 0 + 0 + CF(1) = 1, CF=0
cmp r11d, 2           ; 1 < 2 → CF=1
sbb r12d, 0           ; R12d = 0x100 - 0 - CF(1) = 0xFF, CF=0

; === Memory operand: adc [mem], r64 with carry input ===
cmp r13, 8            ; 5 < 8 → CF=1  (generate carry for next ADC)
adc qword [rdi + 8], r13   ; [0x10000008] = 0x100 + 5 + CF(1) = 0x106

; === SBB rax form, then ADC r64,[mem] ===
sbb rax, 0x42         ; RAX = 0x42 - 0x42 - CF(0) = 0, CF=0
adc r13, [rdi]        ; R13 = 5 + 7 + CF(0) = 12, CF=0

; === SBB same-register with CF=1, then publish lazy PF/AF/CF ===
cmp rbx, 1            ; 0 < 1 → CF=1
sbb r14, r14          ; R14 = -1, CF=1, PF=1, AF=1, SF=1, ZF=0
lahf
movzx eax, ah
mov byte [rdi + 0x10], al
setc byte [rdi + 0x11]
setp byte [rdi + 0x12]

; === imm -1 with AF demanded (lahf) — scalar path, full flag readout ===
mov eax, 5
cmp eax, eax          ; CF=0
sbb eax, -1           ; EAX = 6, CF=1 AF=1 PF=1
mov [rdi + 0x18], eax
lahf
movzx eax, ah
mov byte [rdi + 0x20], al  ; 0x15

mov eax, 5
cmp eax, 6            ; CF=1
sbb eax, -1           ; EAX = 5, CF=1 AF=1 PF=1
mov [rdi + 0x1c], eax
lahf
movzx eax, ah
mov byte [rdi + 0x21], al  ; 0x15

mov eax, 5
cmp eax, eax          ; CF=0
adc eax, -1           ; EAX = 4, CF=1 AF=1 PF=0
mov [rdi + 0x24], eax
lahf
movzx eax, ah
mov byte [rdi + 0x28], al  ; 0x11

mov eax, 5
cmp eax, 6            ; CF=1
adc eax, -1           ; EAX = 5, CF=1 AF=1 PF=1
mov [rdi + 0x2c], eax
lahf
movzx eax, ah
mov byte [rdi + 0x30], al  ; 0x15

mov rbx, 9
cmp rbx, rbx          ; CF=0
sbb rbx, -1           ; RBX = 10, CF=1 AF=1 PF=1
mov [rdi + 0x38], rbx
lahf
movzx eax, ah
mov byte [rdi + 0x40], al  ; 0x15

mov rbx, 9
cmp rbx, 10           ; CF=1
adc rbx, -1           ; RBX = 9, CF=1 AF=1 PF=1
mov [rdi + 0x48], rbx
lahf
movzx eax, ah
mov byte [rdi + 0x50], al  ; 0x15

mov ebx, 0x100
cmp ebx, 2            ; CF=0
sbb ebx, 0            ; EBX = 0x100, CF=0 AF=0 PF=1
mov [rdi + 0x58], ebx
lahf
movzx eax, ah
mov byte [rdi + 0x60], al  ; 0x04

; === imm -1/0 zero-register fold paths (AF dead) — CF chain integrity ===
mov ebx, 3
cmp ebx, 5            ; CF=1
sbb ebx, -1           ; folded: EBX = 3, CF stays 1
sbb ecx, ecx          ; consumes CF from the folded op → ECX = -1
mov [rdi + 0x68], ecx

mov ebx, 0xFFFFFFFF
xor ecx, ecx
cmp rcx, rbx          ; 0 < 0xFF..FF → CF=1
sbb ebx, -1           ; folded, flags demanded for CF: EBX = -1, CF=1
setc cl
mov byte [rdi + 0x6c], cl

mov rbx, 9
xor ecx, ecx
cmp rcx, rbx          ; CF=1
sbb rbx, -1           ; folded 64-bit: RBX = 9, CF stays 1
sbb rcx, rcx          ; RCX = -1
mov [rdi + 0x70], rcx

mov ecx, 4
cmp ecx, ecx          ; CF=0
adc ecx, strict dword 0xFFFFFFFF  ; imm32 (81) form, folded: ECX = 3
mov [rdi + 0x78], ecx

; restore @check_all registers clobbered above
xor ebx, ebx
mov ecx, 1

mov eax, 0
mov r15, 1

hlt
