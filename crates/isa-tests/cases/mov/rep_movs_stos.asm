[init.map]
0x10000000 = rw, 512

[init.mem]
0x10000010 = 7a
0x10000020 = 10 11 12 13
0x10000030 = 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10
0x10000050 = 01 02 03

[init.reg]
r15 = 0x10000000

[expect.reg]
rax = 0x1122334455667788
rcx = 0
rsi = 0x1000004f
rdi = 0x100000d8

[expect.mem]
0x10000080 = 7a
0x10000090 = 10 11 12 13
0x100000a0 = 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10
0x100000b0 = 01 02
0x100000b8 = 05 06 07 08
0x100000c0 = 01 02 03
0x100000d0 = a5 a5 a5 a5 a5
0x100000e0 = 88 77 66 55 44 33 22 11 88 77 66 55 44 33 22 11
--------
cld
mov rsi, r15
add rsi, 0x10
mov rdi, r15
add rdi, 0x80
movsb

mov rsi, r15
add rsi, 0x20
mov rdi, r15
add rdi, 0x90
mov rcx, 4
rep movsb

mov rsi, r15
add rsi, 0x30
mov rdi, r15
add rdi, 0xa0
mov rcx, 2
rep movsq

mov rsi, r15
add rsi, 0x30
mov rdi, r15
add rdi, 0xb0
movsw

mov rsi, r15
add rsi, 0x34
mov rdi, r15
add rdi, 0xb8
mov rcx, 1
rep movsd

std
mov rsi, r15
add rsi, 0x52
mov rdi, r15
add rdi, 0xc2
mov rcx, 3
rep movsb
cld

mov rdi, r15
add rdi, 0xd0
mov rcx, 5
mov al, 0xa5
rep stosb

std
mov rdi, r15
add rdi, 0xe8
mov rcx, 2
mov rax, 0x1122334455667788
rep stosq
cld
hlt
