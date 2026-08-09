; Wrapped-count through-carry rotates on 8/16-bit memory operands must
; preserve the architectural value and flags when the effective count is zero.
; The memory location is writable here so the case validates end-state only;
; dedicated fault cases cover the write-permission check.

[init.map]
0x10000000 = rw, 4096
0x10001000 = rw, 4096

[init.mem]
0x10000000 = 80 00 34 12 81 00 78 56

[init.reg]
rdi = 0x10000000
rsi = 0x10001000

[expect.reg]
rdi = 0x10000000
rsi = 0x10001000
rcx = 0x11

[expect.mem]
0x10000000 = 80 00 34 12 81 00 78 56
0x10001000 = 97 01 97 01 97 01 97 01
--------
mov eax, 0x7fffffff
add eax, 1
stc
rcl byte [rdi + 0], 9
lahf
mov byte [rsi + 0], ah
seto byte [rsi + 1]

mov eax, 0x7fffffff
add eax, 1
stc
rcr word [rdi + 2], 17
lahf
mov byte [rsi + 2], ah
seto byte [rsi + 3]

mov eax, 0x7fffffff
add eax, 1
stc
mov ecx, 9
rcl byte [rdi + 4], cl
lahf
mov byte [rsi + 4], ah
seto byte [rsi + 5]

mov eax, 0x7fffffff
add eax, 1
stc
mov ecx, 17
rcr word [rdi + 6], cl
lahf
mov byte [rsi + 6], ah
seto byte [rsi + 7]
hlt
