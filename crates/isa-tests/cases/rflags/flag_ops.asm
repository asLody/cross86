; Test CLC, STC, CMC, CLD, STD.
;
; Uses LAHF to read CF (bit 0 of AH) after each flag op.
; Uses PUSHFQ to read DF (bit 10 of RFLAGS).
;
; Sequence:
;   STC → LAHF → AH bit 0 = 1 → store
;   CLC → LAHF → AH bit 0 = 0 → store
;   STC + CMC → LAHF → AH bit 0 = 0 → store
;   CLC + CMC → LAHF → AH bit 0 = 1 → store
;   CLD + PUSHFQ → bit 10 = 0 → store
;   STD + PUSHFQ → bit 10 = 1 → store
;   CLD (restore)

[init.reg]
rax = 0
rdi = 0x10000000
rsp = 0x10001000

[init.map]
0x10000000 = rw, 8192

[expect.mem]
0x10000000 = 01 00 00 01 00 01

--------
; STC → CF=1
stc
lahf
shr eax, 8
and eax, 1
mov byte [rdi], al

; CLC → CF=0
clc
lahf
shr eax, 8
and eax, 1
mov byte [rdi + 1], al

; STC + CMC → CF=0
stc
cmc
lahf
shr eax, 8
and eax, 1
mov byte [rdi + 2], al

; CLC + CMC → CF=1
clc
cmc
lahf
shr eax, 8
and eax, 1
mov byte [rdi + 3], al

; CLD → DF=0
cld
pushfq
pop rax
shr eax, 10
and eax, 1
mov byte [rdi + 4], al

; STD → DF=1
std
pushfq
pop rax
shr eax, 10
and eax, 1
mov byte [rdi + 5], al

cld
hlt
