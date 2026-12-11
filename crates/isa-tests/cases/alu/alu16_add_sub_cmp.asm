[init.reg]
rax = 0x1122334455667788
rbx = 0x99AABBCCDDEEFF10
rcx = 0x0102030405060708
rdx = 0x8877665544332211
r8 = 0
r9 = 0
r10 = 0
r11 = 0
r12 = 0
rdi = 0x10000000

[init.map]
0x10000000 = rw, 256

[init.mem]
0x10000000 = 34 12 78 56 FF FF 00 80 02 00 01 00 00 80 01 00 FF FF

[expect.reg]
rax = 0x1122334455667797
rbx = 0x99AABBCCDDEE8778
rcx = 0x010203040506B090
rdx = 0x8877665544337889
r8 = 1
r9 = 1
r10 = 1
r11 = 1
r12 = 1

[expect.mem]
0x10000000 = B3 A0 78 56 33 12 FF 7F 01 00 02 00 00 80 01 00 FF FF

--------
add ax, bx
add word [rdi], cx
add dx, word [rdi + 2]
add word [rdi + 4], 0x1234
add word [rdi + 6], byte -1
add ax, 0x0100

sub bx, ax
sub word [rdi], dx
sub cx, word [rdi + 2]
sub word [rdi + 8], 0x0001
sub word [rdi + 10], byte -1
sub ax, 0x0001

cmp ax, bx
setb r8b
cmp word [rdi + 12], cx
setb r9b
cmp ax, 0x7797
setz r10b
cmp word [rdi + 14], 0x0001
setz r11b
cmp word [rdi + 16], byte -1
setz r12b

hlt
