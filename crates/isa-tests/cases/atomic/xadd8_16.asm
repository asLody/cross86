[init.reg]
rdi = 0x10000000
rsi = 0x10000100

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = FF 00 FF 7F 7F 00 FF FF

[expect.mem]
0x10000000 = 00 00 00 80 80 00 00 00
0x10000100 = 00 00 47 01 00 80 FF 7F 96 01 FF 00 57 00 FF 7F 00 80 96 01 7F 80 92 01 FF FF 00 00 57 00

--------
; Reg/reg 8-bit alias on a high byte: final destination must win when src == dst.
mov ax, 0x8000
xadd ah, ah
mov [rsi + 0], ax
lahf
mov [rsi + 2], ah
seto byte [rsi + 3]

; Reg/reg 16-bit exchange plus full ADD flags.
mov ax, 0x7FFF
mov dx, 0x0001
xadd ax, dx
mov [rsi + 4], ax
mov [rsi + 6], dx
lahf
mov [rsi + 8], ah
seto byte [rsi + 9]

; Byte memory form without LOCK.
mov bl, 0x01
xadd byte [rdi + 0], bl
mov [rsi + 10], bl
mov al, [rdi + 0]
mov [rsi + 11], al
lahf
mov [rsi + 12], ah
seto byte [rsi + 13]

; Word memory form with LOCK.
mov cx, 0x0001
lock xadd word [rdi + 2], cx
mov [rsi + 14], cx
mov ax, [rdi + 2]
mov [rsi + 16], ax
lahf
mov [rsi + 18], ah
seto byte [rsi + 19]

; Byte memory form with LOCK.
mov dl, 0x01
lock xadd byte [rdi + 4], dl
mov [rsi + 20], dl
mov al, [rdi + 4]
mov [rsi + 21], al
lahf
mov [rsi + 22], ah
seto byte [rsi + 23]

; Word memory form without LOCK.
mov bx, 0x0001
xadd word [rdi + 6], bx
mov [rsi + 24], bx
mov ax, [rdi + 6]
mov [rsi + 26], ax
lahf
mov [rsi + 28], ah
seto byte [rsi + 29]
hlt
