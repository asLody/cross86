; Test newly added 8-bit / 16-bit shift and double-shift forms.
; Executes representative semantics and keeps the remaining variants in dead
; code for decode coverage.

@exit trap

[init.reg]
rdi = 0x10000000
rbp = 0

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 80 00 06 00

[expect.reg]
rax = 0x000000000000234A
rcx = 0x000000000000F800
rdx = 0x0000000000000003
rsi = 0x0000000000000006
rbp = 0x000000000000D123
r8  = 0x0000000000000010

[expect.mem]
0x10000000 = 00
0x10000002 = 03 00

--------
mov r8b, 1
shl r8b, 4

mov cx, 0x8000
sar cx, 4

mov dx, 0x0030
shr dx, 4

mov si, 0x0003
sal si, 1

mov ax, 0x1234
mov bx, 0xABCD
shld ax, bx, 4

mov bp, 0x1234
shrd bp, bx, 4

shl byte [rdi], 1
shr word [rdi + 2], 1

hlt

; Dead code coverage for the rest of the shift family.
mov cl, 1
shl r8b, 1
shl r8b, cl
sal r8b, 2
sal r8b, 1
sal r8b, cl
shr r8b, 2
shr r8b, 1
shr r8b, cl
sar r8b, 2
sar r8b, 1
sar r8b, cl
shl word [rdi + 2], 2
shl word [rdi + 2], 1
shl word [rdi + 2], cl
sal word [rdi + 2], 2
sal word [rdi + 2], 1
sal word [rdi + 2], cl
shr word [rdi + 2], 2
shr word [rdi + 2], cl
sar word [rdi + 2], 2
sar word [rdi + 2], 1
sar word [rdi + 2], cl
shld ax, bx, cl
shrd bp, bx, cl
