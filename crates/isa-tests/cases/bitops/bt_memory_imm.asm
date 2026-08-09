; Test BT/BTS/BTR/BTC immediate memory forms across 64/32/16-bit widths.

[init.reg]
rdi = 0x10000000
rsi = 0x10000100

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 20 00 00 00 00 00 00 00
0x10000008 = 00 00 00 00
0x10000010 = 10 00
0x10000018 = 00 00 00 00 00 00 00 00

[expect.mem]
0x10000000 = 00 00 00 00 00 00 00 00
0x10000008 = 00 00 00 00
0x10000010 = 00 00
0x10000018 = 00 00 00 00 00 00 00 00
0x10000100 = 01 01 00 00 01 00 01 01 00 00 01 00

--------
; 64-bit non-LOCK immediate path.
bt qword [rdi + 0x00], 5
setc byte [rsi + 0]
btr qword [rdi + 0x00], 5
setc byte [rsi + 1]
bt qword [rdi + 0x00], 5
setc byte [rsi + 2]

; 32-bit immediate path, including one LOCKed writer.
lock bts dword [rdi + 0x08], 31
setc byte [rsi + 3]
btc dword [rdi + 0x08], 31
setc byte [rsi + 4]
bt dword [rdi + 0x08], 31
setc byte [rsi + 5]

; 16-bit non-LOCK immediate path.
bt word [rdi + 0x10], 4
setc byte [rsi + 6]
btc word [rdi + 0x10], 4
setc byte [rsi + 7]
bt word [rdi + 0x10], 4
setc byte [rsi + 8]

; 64-bit LOCK immediate path.
lock bts qword [rdi + 0x18], 1
setc byte [rsi + 9]
lock btc qword [rdi + 0x18], 1
setc byte [rsi + 10]
bt qword [rdi + 0x18], 1
setc byte [rsi + 11]

hlt
