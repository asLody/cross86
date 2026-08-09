; Test 16-bit BSF/BSR/BT/BTS/BTR/BTC.
; Covers: bsf_r16_rm16, bsr_r16_rm16,
;         bt_rm16_r16, bt_rm16_imm8,
;         bts_rm16_r16, bts_rm16_imm8,
;         btr_rm16_r16, btr_rm16_imm8,
;         btc_rm16_r16, btc_rm16_imm8

[init.reg]
rax = 0x8000
rbx = 1
rcx = 0
rdx = 0
rsi = 0x10000000
r8 = 1
r9 = 1
r10 = 0

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 01 00
0x10000008 = 00 04

[expect.reg]
rcx = 10
rdx = 15
r8 = 3

[expect.mem]
0x10000000 = 00 00
0x10000008 = 00 04

--------
bsf dx, ax                ; 0x8000 -> bit 15
bsr cx, word [rsi + 8]    ; 0x0400 -> bit 10

bt r8w, r9w               ; reg index path
bt word [rsi], 0          ; imm index path

bts r8w, r9w              ; 1 -> 3
bts word [rsi], 1         ; 1 -> 3

btr r8w, r9w              ; 3 -> 1
btr word [rsi], 0         ; 3 -> 2

btc r8w, r9w              ; 1 -> 3
btc word [rsi], 1         ; 2 -> 0

hlt
