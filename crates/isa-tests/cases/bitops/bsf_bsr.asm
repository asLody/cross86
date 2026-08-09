[init.reg]
rax = 0x0000000000000080
rbx = 0x8000000000000000
rcx = 0x0000000000000001
rdx = 0x00000000FFFFFFFF
rsi = 0x0000000000001000
r8 = 0x00000080
r9 = 0x80000000
r10 = 0x00000001

[expect.reg]
rax = 7
rbx = 63
rcx = 0
rdx = 31
rsi = 12
r8 = 7
r9 = 31
r10 = 0
--------
; BSF 64-bit: find lowest set bit
bsf rax, rax          ; 0x80 -> bit 7
bsf rcx, rcx          ; 0x1 -> bit 0
bsf rsi, rsi          ; 0x1000 -> bit 12

; BSR 64-bit: find highest set bit
bsr rbx, rbx          ; 0x8000000000000000 -> bit 63
bsr rdx, rdx          ; 0xFFFFFFFF -> bit 31

; BSF 32-bit
bsf r8d, r8d          ; 0x80 -> bit 7
bsf r10d, r10d        ; 0x1 -> bit 0

; BSR 32-bit
bsr r9d, r9d          ; 0x80000000 -> bit 31

hlt
