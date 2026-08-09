; Test 8-bit NOT, NEG, INC, DEC on low-byte, high-byte, and memory.
;
; Covers: not_rm8, neg_rm8, inc_rm8, dec_rm8

[init.reg]
rax = 0x1122334455660088
rbx = 0xAABBCCDD0000FF05
rcx = 0x000000000000007F
rdx = 0x0000000000000001
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = FF 05 80 00 00 00 00 00

[expect.reg]
; NOT al: 0x88 -> 0x77; upper bits unchanged
rax = 0x1122334455660077
; NOT bh: 0xFF -> 0x00 (byte at bits [15:8] of RBX)
; Then INC bl: 0x05 -> 0x06
rbx = 0xAABBCCDD00000006
; INC cl: 0x7F -> 0x80
rcx = 0x0000000000000080
; DEC dl: 0x01 -> 0x00
rdx = 0x0000000000000000
; r8 gets NEG result: 0 - 0x05 = 0xFB
r8 = 0x00000000000000FB

[expect.mem]
; [rdi+0]: NOT 0xFF -> 0x00
; [rdi+1]: INC 0x05 -> 0x06
; [rdi+2]: NEG 0x80 -> 0x80 (two's complement of -128 wraps)
; [rdi+3]: DEC 0x00 -> 0xFF
0x10000000 = 00 06 80 FF 00 00 00 00

--------
; --- NOT 8-bit ---
not al                      ; AL: 0x88 -> 0x77
not bh                      ; BH: 0xFF -> 0x00
not byte [rdi]              ; [rdi+0]: 0xFF -> 0x00

; --- NEG 8-bit ---
mov r8b, 5
neg r8b                     ; r8b = 0 - 5 = 0xFB
neg byte [rdi + 2]          ; [rdi+2]: 0 - 0x80 = 0x80

; --- INC 8-bit ---
inc cl                      ; CL: 0x7F -> 0x80
inc bl                      ; BL: 0x05 -> 0x06
inc byte [rdi + 1]          ; [rdi+1]: 0x05 -> 0x06

; --- DEC 8-bit ---
dec dl                      ; DL: 0x01 -> 0x00
dec byte [rdi + 3]          ; [rdi+3]: 0x00 -> 0xFF

hlt
