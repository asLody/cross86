; Test multiply and divide instructions.
;
; Covers: imul_r64_rm64, imul_r32_rm32,
;         imul_r64_rm64_imm32, imul_r32_rm32_imm32,
;         imul_r64_rm64_imm8, imul_r32_rm32_imm8,
;         mul_rm64, mul_rm32, imul_rm64, imul_rm32,
;         div_rm32, idiv_rm32

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
; qword 7 for imul r64, [mem]
0x10000000 = 07 00 00 00 00 00 00 00
; dword 3 for mul [mem32]
0x10000008 = 03 00 00 00 00 00 00 00

[expect.reg]
rax = 0x000000000000A410
rbx = 0x000000000000001C
rcx = 0x0000000000005208
rdx = 0x000000000000007E
r8  = 0x0000000000000023
r9  = 0x0000000000000007
r10 = 0x000000000000002A
r11 = 0x0000000000000069

--------
; === 1-operand MUL/IMUL and DIV/IDIV (clobber RAX/RDX) ===

; MUL r64: RDX:RAX = RAX * src (unsigned)
mov rax, 6
mov rbx, 7
mul rbx                      ; RAX=42, RDX=0

; MUL [mem32]: EDX:EAX = EAX * [mem] (unsigned 32-bit)
mov eax, 4
mul dword [rdi + 8]          ; EAX = 4*3 = 12, EDX = 0

; IMUL 1-op r64: RDX:RAX = RAX * src (signed)
mov rax, -3
imul rbx                     ; (-3)*7 = -21; RAX=0xFFFFFFFFFFFFFFEB

; IMUL 1-op r32: EDX:EAX = EAX * src (signed 32-bit)
mov eax, -5
mov r8d, 3
imul r8d                     ; (-5)*3 = -15; EAX=0xFFFFFFF1, EDX=0xFFFFFFFF

; DIV r32: EDX:EAX / src → EAX=quot, EDX=rem (unsigned)
mov edx, 0
mov eax, 17
mov r8d, 5
div r8d                      ; 17/5 = 3 rem 2; EAX=3, EDX=2

; IDIV r32: EDX:EAX / src → EAX=quot, EDX=rem (signed)
mov edx, 0xFFFFFFFF
mov eax, 0xFFFFFFEF          ; EDX:EAX = -17
mov r9d, 5
idiv r9d                     ; -17/5 = -3 rem -2; EAX=0xFFFFFFFD, EDX=0xFFFFFFFE

; === 2-operand IMUL (dst = dst * src, no RAX/RDX clobber) ===

mov r8d, 5
mov r9d, 7
imul r8d, r9d                ; r8d = 35 = 0x23

mov rbx, 4
imul rbx, r9                 ; rbx = 4*7 = 28 = 0x1C

mov r10, 6
imul r10, qword [rdi]        ; r10 = 6*7 = 42 = 0x2A

; === 3-operand IMUL (dst = src * imm) ===

imul r11d, r8d, 3            ; r11d = 35*3 = 105 = 0x69 [imm8]
imul rdx, r10, 3             ; rdx = 42*3 = 126 = 0x7E [imm8]
imul ecx, r11d, 200          ; ecx = 105*200 = 21000 = 0x5208 [imm32]
imul rax, r10, 1000          ; rax = 42*1000 = 42000 = 0xA410 [imm32]

hlt
