[init.reg]
rax = 0x00000000000000FF
rbx = 7
rcx = 0x00000000AAAAAAAA
rdx = 0
rsi = 0x8000000000000001
r8 = 0x00000000
r9 = 0x00000000FFFFFFFF
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = FF 00 00 00 00 00 00 00

[expect.reg]
; After BTS rdx, 5 -> rdx = 0x20
rdx = 0x20
; After BTR rax, 0 -> rax = 0xFE (clear bit 0)
rax = 0x00000000000000FE
; After BTC r9, 0 -> r9 = 0xFFFFFFFE (complement bit 0)
r9 = 0x00000000FFFFFFFE
; After BTS r8d, 31 -> r8 = 0x80000000
r8 = 0x0000000080000000
--------
; BT reg, reg - test bit 7 of rax (should be 1)
bt rax, rbx

; BT reg, imm8 - test bit 1 of rcx (0xAAAAAAAA bit1 = 1)
bt ecx, 1

; BTS reg, imm8 - set bit 5 of rdx (was 0)
bts rdx, 5

; BTR reg, imm8 - clear bit 0 of rax
btr rax, 0

; BTC reg, imm8 - complement bit 0 of r9d
btc r9d, 0

; BTS reg, imm8 - set bit 31 of r8d
bts r8d, 31

; BT 64-bit with high bit
bt rsi, 63

hlt
