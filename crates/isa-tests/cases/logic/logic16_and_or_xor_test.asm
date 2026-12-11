[init.reg]
rax = 0x111122223333F0F0
rbx = 0xAAAA0000BBBB0FF0
rcx = 0x12340000567800FF
rdx = 0x99990000EEEEF00F
r8 = 0
r9 = 0
r10 = 0
r11 = 0
rdi = 0x10000000

[init.map]
0x10000000 = rw, 256

[init.mem]
0x10000000 = FF FF 0F 0F 34 12 F0 00 00 80 01 00 F0 00

[expect.reg]
rax = 0x11112222333300FF
rbx = 0xAAAA0000BBBB8FF0
rcx = 0x1234000056780FFF
rdx = 0x99990000EEEE0F00
r8 = 0
r9 = 1
r10 = 0
r11 = 1

[expect.mem]
0x10000000 = 00 0F 0F 0F 34 00 F0 00 CB 92 00 00 F0 00

--------
and ax, bx
and word [rdi], cx
and dx, word [rdi + 2]
and word [rdi + 4], 0x00FF
and word [rdi + 6], byte -16
and ax, 0x0F0F

or bx, ax
or word [rdi], dx
or cx, word [rdi + 2]
or word [rdi + 8], 0x1234
or word [rdi + 10], byte -1
or ax, 0x8000

xor bx, ax
xor word [rdi], cx
xor dx, word [rdi + 2]
xor word [rdi + 8], 0x00FF
xor word [rdi + 10], byte -1
xor ax, 0x80FF

test ax, bx
setz r8b
setnz r9b
test word [rdi + 12], 0x00F0
setz r10b
test ax, 0x8000
setz r11b

hlt
