; Test 16-bit MOVZX/MOVSX forms preserve upper 48 bits and handle high-byte sources.
; Covers: movzx_r16_rm8, movzx_r16_rm16, movsx_r16_rm8, movsx_r16_rm16

[init.reg]
rax = 0x1122334455667788
rbx = 0x88776655443380AA
rcx = 0x0123456789ABCDEF
rdx = 0xFEDCBA9876543210
rbp = 0xCAFEBABEDEAD1111
rdi = 0x10000000
rsi = 0xAAAABBBBCCCCDDDD
r8 = 0x0102030405060708
r9 = 0x1112131415161718
r10 = 0x9999AAAABBBBCCCC
r11 = 0xDDDDEEEEFFFF0000
r12 = 0x22223333444455EF
r13 = 0x3333444455558001
r14 = 0x4444555566667777

[init.map]
0x10000000 = rw, 64

[init.mem]
0x10000000 = 80 7F 00 80 FF 7F 34 12

[expect.reg]
rax = 0x1122334455660077
rbx = 0x88776655443380AA
rcx = 0x0123456789AB8001
rdx = 0xFEDCBA987654FF80
rbp = 0xCAFEBABEDEADFF80
rsi = 0xAAAABBBBCCCC8000
r8 = 0x01020304050600EF
r9 = 0x111213141516FFEF
r10 = 0x9999AAAABBBB7FFF
r11 = 0xDDDDEEEEFFFF00FF
r12 = 0x22223333444455EF
r13 = 0x3333444455558001
r14 = 0x4444555566668001

--------
; NASM rejects some valid r16 0F B7/BF spellings in 64-bit mode, so encode
; those forms directly to keep the ISA coverage.
db 0x66, 0x0f, 0xb7, 0x77, 0x02   ; movzx si, word [rdi + 2]
movsx bp, byte [rdi]
db 0x66, 0x44, 0x0f, 0xbf, 0x57, 0x04 ; movsx r10w, word [rdi + 4]
movzx r11w, byte [rdi + 4]
movzx ax, ah
movsx dx, bh
movzx r8w, r12b
movsx r9w, r12b
db 0x66, 0x41, 0x0f, 0xb7, 0xcd   ; movzx cx, r13w
db 0x66, 0x45, 0x0f, 0xbf, 0xf5   ; movsx r14w, r13w
hlt
