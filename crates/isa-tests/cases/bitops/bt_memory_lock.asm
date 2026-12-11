; Test BT/BTS/BTR/BTC memory semantics with dynamic register indices and LOCK.

[init.reg]
rdi = 0x10000000
rsi = 0x10000100

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 00 00 00 00 00 00 00 00 40 00 00 00 00 00 00 00
0x10000010 = 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
0x10000020 = 00 00 00 00 20 00 00 00
0x10000030 = 00 00 00 00
0x10000040 = 00 00 10 00

[expect.mem]
0x10000000 = 00 00 00 00 00 00 00 00 40 00 00 00 00 00 00 00
0x10000010 = 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
0x10000020 = 00 00 00 00 00 00 00 00
0x10000030 = 00 00 00 80
0x10000040 = 00 00 00 00
0x10000100 = 01 00 01 01 00 01 01 00 00 01 01 01 00

--------
mov rcx, 70

; 64-bit dynamic memory bit selection crosses into the second qword.
bt qword [rdi], rcx
setc byte [rsi + 0]

; Non-LOCK writeback to the second qword, then LOCKed complement back to zero.
bts qword [rdi + 0x10], rcx
setc byte [rsi + 1]
bt qword [rdi + 0x10], rcx
setc byte [rsi + 2]
lock btc qword [rdi + 0x10], rcx
setc byte [rsi + 3]
bt qword [rdi + 0x10], rcx
setc byte [rsi + 4]

mov edx, 37

; 32-bit dynamic memory bit selection crosses into the second dword.
bt dword [rdi + 0x20], edx
setc byte [rsi + 5]
btr dword [rdi + 0x20], edx
setc byte [rsi + 6]
bt dword [rdi + 0x20], edx
setc byte [rsi + 7]

; LOCKed immediate path.
lock bts dword [rdi + 0x30], 31
setc byte [rsi + 8]
bt dword [rdi + 0x30], 31
setc byte [rsi + 9]

mov bx, 20

; 16-bit dynamic memory bit selection crosses into the second word.
bt word [rdi + 0x40], bx
setc byte [rsi + 10]
lock btr word [rdi + 0x40], bx
setc byte [rsi + 11]
bt word [rdi + 0x40], bx
setc byte [rsi + 12]

hlt
