; FS/GS overrides apply to the source of LODS/MOVS/CMPS. The architectural
; index register still contains the segment-relative offset after writeback.

[init.map]
0x10000000 = rw, 512

[init.mem]
0x10000010 = 7a
0x10000030 = 11 22 33
0x10000040 = 5a
0x10000050 = 5a

[init.reg]
gs_base = 0x10000000

[expect.reg]
rax = 0x7a
rcx = 0
rsi = 0x41
rdi = 0x10000051
rflags = 0x246
gs_base = 0x10000000

[expect.mem]
0x10000080 = 11 22 33

--------
cld
mov rsi, 0x10
db 0x65, 0xac             ; lodsb al, gs:[rsi]

mov rsi, 0x30
mov rdi, 0x10000080
mov rcx, 3
db 0x65, 0xf3, 0xa4       ; rep movsb [rdi], gs:[rsi]

mov rsi, 0x40
mov rdi, 0x10000050
db 0x65, 0xa6             ; cmpsb gs:[rsi], [rdi]
hlt
