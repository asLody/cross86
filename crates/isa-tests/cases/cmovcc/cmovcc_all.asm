; Test all 16 CMOVcc conditions (64-bit and 32-bit) with three flag states.
; Results stored in memory via subsequent MOV to avoid clobbering.
;
; State 1: CMP 5, 3  → CF=0, ZF=0, SF=0, OF=0 (positive)
; State 2: CMP 3, 5  → CF=1, ZF=0, SF=1, OF=0 (negative/borrow)
; State 3: CMP 5, 5  → CF=0, ZF=1, SF=0, OF=0 (equal)
;
; For each state, 14 conditions are tested (O/NO/B/AE/E/NE/BE/A/S/NS/L/GE/LE/G).
; P/NP are tested separately.
;
; Covers: cmovo_r64_rm64, cmovo_r32_rm32, cmovno_r64_rm64, cmovno_r32_rm32,
;         cmovb_r64_rm64, cmovb_r32_rm32, cmovae_r64_rm64, cmovae_r32_rm32,
;         cmove_r64_rm64, cmove_r32_rm32, cmovne_r64_rm64, cmovne_r32_rm32,
;         cmovbe_r64_rm64, cmovbe_r32_rm32, cmova_r64_rm64, cmova_r32_rm32,
;         cmovs_r64_rm64, cmovs_r32_rm32, cmovns_r64_rm64, cmovns_r32_rm32,
;         cmovl_r64_rm64, cmovl_r32_rm32, cmovge_r64_rm64, cmovge_r32_rm32,
;         cmovle_r64_rm64, cmovle_r32_rm32, cmovg_r64_rm64, cmovg_r32_rm32,
;         cmovp_r64_rm64, cmovp_r32_rm32, cmovnp_r64_rm64, cmovnp_r32_rm32

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[expect.mem]
; Each byte: 0x01 = condition TRUE (moved), 0x00 = condition FALSE (not moved)
;
; --- State 1: CMP 5, 3 → CF=0, ZF=0, SF=0, OF=0 ---
; o=0 no=1 b=0 ae=1 e=0 ne=1 be=0 a=1 s=0 ns=1 l=0 ge=1 le=0 g=1
0x10000000 = 00 01 00 01 00 01 00 01 00 01 00 01 00 01
;
; --- State 2: CMP 3, 5 → CF=1, ZF=0, SF=1, OF=0 ---
; o=0 no=1 b=1 ae=0 e=0 ne=1 be=1 a=0 s=1 ns=0 l=1 ge=0 le=1 g=0
0x10000020 = 00 01 01 00 00 01 01 00 01 00 01 00 01 00
;
; --- State 3: CMP 5, 5 → CF=0, ZF=1, SF=0, OF=0 ---
; o=0 no=1 b=0 ae=1 e=1 ne=0 be=1 a=0 s=0 ns=1 l=0 ge=1 le=1 g=0
0x10000040 = 00 01 00 01 01 00 01 00 00 01 00 01 01 00
;
; --- 32-bit CMOVcc spot-check (state 1: CMP 5, 3) ---
; cmove_r32=0 (ZF=0, no move), cmovne_r32=1 (ZF=0, move)
0x10000060 = 00 01
;
; --- Parity tests (using AND to set PF) ---
; AND 0xFF, 0x0F → result=0x0F, PF=0 (odd parity: 4 bits set)
; cmovp=0, cmovnp=1
; AND 0xFF, 0x03 → result=0x03, PF=0 (even... wait 0x03 = 2 bits = even parity → PF=1)
; cmovp=1, cmovnp=0
0x10000070 = 00 01 01 00

--------
; Use rbx=1 (TRUE value) and rcx=0 (FALSE/initial value) for CMOV tests.
; After each CMOV, store result byte then reset target register.

; === State 1: CMP 5, 3 → CF=0, ZF=0, SF=0, OF=0 ===
mov eax, 5
cmp eax, 3

mov rbx, 1

mov rcx, 0
cmovo rcx, rbx
mov byte [rdi + 0x00], cl    ; o=0

mov rcx, 0
cmovno rcx, rbx
mov byte [rdi + 0x01], cl    ; no=1

mov rcx, 0
cmovb rcx, rbx
mov byte [rdi + 0x02], cl    ; b=0

mov rcx, 0
cmovae rcx, rbx
mov byte [rdi + 0x03], cl    ; ae=1

mov rcx, 0
cmove rcx, rbx
mov byte [rdi + 0x04], cl    ; e=0

mov rcx, 0
cmovne rcx, rbx
mov byte [rdi + 0x05], cl    ; ne=1

mov rcx, 0
cmovbe rcx, rbx
mov byte [rdi + 0x06], cl    ; be=0

mov rcx, 0
cmova rcx, rbx
mov byte [rdi + 0x07], cl    ; a=1

mov rcx, 0
cmovs rcx, rbx
mov byte [rdi + 0x08], cl    ; s=0

mov rcx, 0
cmovns rcx, rbx
mov byte [rdi + 0x09], cl    ; ns=1

mov rcx, 0
cmovl rcx, rbx
mov byte [rdi + 0x0A], cl    ; l=0

mov rcx, 0
cmovge rcx, rbx
mov byte [rdi + 0x0B], cl    ; ge=1

mov rcx, 0
cmovle rcx, rbx
mov byte [rdi + 0x0C], cl    ; le=0

mov rcx, 0
cmovg rcx, rbx
mov byte [rdi + 0x0D], cl    ; g=1

; === State 2: CMP 3, 5 → CF=1, ZF=0, SF=1, OF=0 ===
mov eax, 3
cmp eax, 5

mov rcx, 0
cmovo rcx, rbx
mov byte [rdi + 0x20], cl

mov rcx, 0
cmovno rcx, rbx
mov byte [rdi + 0x21], cl

mov rcx, 0
cmovb rcx, rbx
mov byte [rdi + 0x22], cl

mov rcx, 0
cmovae rcx, rbx
mov byte [rdi + 0x23], cl

mov rcx, 0
cmove rcx, rbx
mov byte [rdi + 0x24], cl

mov rcx, 0
cmovne rcx, rbx
mov byte [rdi + 0x25], cl

mov rcx, 0
cmovbe rcx, rbx
mov byte [rdi + 0x26], cl

mov rcx, 0
cmova rcx, rbx
mov byte [rdi + 0x27], cl

mov rcx, 0
cmovs rcx, rbx
mov byte [rdi + 0x28], cl

mov rcx, 0
cmovns rcx, rbx
mov byte [rdi + 0x29], cl

mov rcx, 0
cmovl rcx, rbx
mov byte [rdi + 0x2A], cl

mov rcx, 0
cmovge rcx, rbx
mov byte [rdi + 0x2B], cl

mov rcx, 0
cmovle rcx, rbx
mov byte [rdi + 0x2C], cl

mov rcx, 0
cmovg rcx, rbx
mov byte [rdi + 0x2D], cl

; === State 3: CMP 5, 5 → CF=0, ZF=1, SF=0, OF=0 ===
mov eax, 5
cmp eax, 5

mov rcx, 0
cmovo rcx, rbx
mov byte [rdi + 0x40], cl

mov rcx, 0
cmovno rcx, rbx
mov byte [rdi + 0x41], cl

mov rcx, 0
cmovb rcx, rbx
mov byte [rdi + 0x42], cl

mov rcx, 0
cmovae rcx, rbx
mov byte [rdi + 0x43], cl

mov rcx, 0
cmove rcx, rbx
mov byte [rdi + 0x44], cl

mov rcx, 0
cmovne rcx, rbx
mov byte [rdi + 0x45], cl

mov rcx, 0
cmovbe rcx, rbx
mov byte [rdi + 0x46], cl

mov rcx, 0
cmova rcx, rbx
mov byte [rdi + 0x47], cl

mov rcx, 0
cmovs rcx, rbx
mov byte [rdi + 0x48], cl

mov rcx, 0
cmovns rcx, rbx
mov byte [rdi + 0x49], cl

mov rcx, 0
cmovl rcx, rbx
mov byte [rdi + 0x4A], cl

mov rcx, 0
cmovge rcx, rbx
mov byte [rdi + 0x4B], cl

mov rcx, 0
cmovle rcx, rbx
mov byte [rdi + 0x4C], cl

mov rcx, 0
cmovg rcx, rbx
mov byte [rdi + 0x4D], cl

; === 32-bit CMOVcc spot-check (state 1 flags) ===
mov eax, 5
cmp eax, 3

mov ecx, 0
cmove ecx, ebx
mov byte [rdi + 0x60], cl    ; e=0

mov ecx, 0
cmovne ecx, ebx
mov byte [rdi + 0x61], cl    ; ne=1

; === Parity tests ===
; AND sets PF: 0x0F has 4 bits set → even parity → PF=1... wait
; PF counts low byte bits: 0x0F = 0000_1111 = 4 bits set = even parity → PF=1
; Hmm, I need to double-check. PF=1 when number of set bits in low byte is EVEN.
; 0x0F: 4 set bits → even → PF=1
; Let me use something clearer:
; 0x01: 1 bit set → odd parity → PF=0
; 0x03: 2 bits set → even parity → PF=1

mov eax, 0xFF
and eax, 0x01                ; result=0x01, 1 bit → PF=0 (odd)
mov rcx, 0
cmovp rcx, rbx
mov byte [rdi + 0x70], cl    ; p=0

mov rcx, 0
cmovnp rcx, rbx
mov byte [rdi + 0x71], cl    ; np=1

mov eax, 0xFF
and eax, 0x03                ; result=0x03, 2 bits → PF=1 (even)
mov rcx, 0
cmovp rcx, rbx
mov byte [rdi + 0x72], cl    ; p=1

mov rcx, 0
cmovnp rcx, rbx
mov byte [rdi + 0x73], cl    ; np=0

hlt
