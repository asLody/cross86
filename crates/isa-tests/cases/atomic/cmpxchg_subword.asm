; Subword CMPXCHG coverage: reg/mem, success/failure, alias, lock, and flags.
; Covers: cmpxchg_rm8_r8, cmpxchg_rm16_r16

[init.reg]
rdi = 0x10000000
rsi = 0x10000100

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 22 7F 34 12 FF 7F

[expect.mem]
0x10000000 = 99 7F CD AB FF 7F
0x10000100 = FF 77 66 55 44 33 22 11 46 00
0x10000110 = 7F 00 00 00 00 00 00 00 00 7F 00 00 00 00 00 00 12 01
0x10000130 = 57 13 BC 9A 78 56 34 12 46 00
0x10000140 = FF 7F 00 00 00 00 00 00 FF 7F 00 00 00 00 00 00 12 01
0x10000160 = 22 00 00 00 00 00 00 00 46 00
0x10000170 = 7F 00 00 00 00 00 00 00 12 01
0x10000180 = 34 12 00 00 00 00 00 00 46 00
0x10000190 = FF 7F 00 00 00 00 00 00 12 01

--------
; Reg8 alias success: AL is both accumulator and destination.
mov rax, 0x1122334455667788
mov rbx, 0x8899AABBCCDDEEFF
cmpxchg al, bl
mov [rsi + 0x00], rax
lahf
mov [rsi + 0x08], ah
seto byte [rsi + 0x09]

; Reg8 failure with a high-byte destination: flags must come from AL - CH.
mov rax, 0x0000000000000080
mov rcx, 0x0000000000007F00
mov rdx, 0x0000000000000042
cmpxchg ch, dl
mov [rsi + 0x10], rax
mov [rsi + 0x18], rcx
lahf
mov [rsi + 0x20], ah
seto byte [rsi + 0x21]

; Reg16 alias success: AX is both accumulator and destination.
mov rax, 0x123456789ABCDEF0
mov rbp, 0x0000000000001357
cmpxchg ax, bp
mov [rsi + 0x30], rax
lahf
mov [rsi + 0x38], ah
seto byte [rsi + 0x39]

; Reg16 failure: flags must come from AX - DX.
mov rax, 0x0000000000008000
mov rdx, 0x0000000000007FFF
mov rbx, 0x0000000000002222
cmpxchg dx, bx
mov [rsi + 0x40], rax
mov [rsi + 0x48], rdx
lahf
mov [rsi + 0x50], ah
seto byte [rsi + 0x51]

; Mem8 LOCK success.
mov rax, 0x0000000000000022
mov rbx, 0x0000000000000099
lock cmpxchg byte [rdi], bl
mov [rsi + 0x60], rax
lahf
mov [rsi + 0x68], ah
seto byte [rsi + 0x69]

; Mem8 unlocked failure.
mov rax, 0x0000000000000080
mov rdx, 0x0000000000000033
cmpxchg byte [rdi + 1], dl
mov [rsi + 0x70], rax
lahf
mov [rsi + 0x78], ah
seto byte [rsi + 0x79]

; Mem16 LOCK success.
mov rax, 0x0000000000001234
mov rbx, 0x000000000000ABCD
lock cmpxchg word [rdi + 2], bx
mov [rsi + 0x80], rax
lahf
mov [rsi + 0x88], ah
seto byte [rsi + 0x89]

; Mem16 unlocked failure.
mov rax, 0x0000000000008000
mov rcx, 0x0000000000009999
cmpxchg word [rdi + 4], cx
mov [rsi + 0x90], rax
lahf
mov [rsi + 0x98], ah
seto byte [rsi + 0x99]
hlt
