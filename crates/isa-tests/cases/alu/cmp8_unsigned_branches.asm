; Byte-compare branch outcomes across the unsigned fast path (ja/jb/je read
; only CF/ZF), the high-byte form, the memory form, and a signed consumer
; (jg) that must keep the full-flag compare.

[init.map]
0x10000000 = rw, 16

[init.mem]
0x10000000 = 05

[init.reg]
rax = 0x1290
rbx = 0
rdi = 0x10000000

[expect.reg]
rax = 0xff90
rbx = 0x3d
rdi = 0x10000000
--------
cmp al, 0x10
ja b1
jmp n1
b1: or rbx, 1
n1:
cmp al, 0x10
jg b2
jmp n2
b2: or rbx, 2
n2:
cmp al, 0x90
je b3
jmp n3
b3: or rbx, 4
n3:
mov ah, 0xff
cmp ah, 0x01
ja b4
jmp n4
b4: or rbx, 8
n4:
cmp byte [rdi], 0x20
jb b5
jmp n5
b5: or rbx, 16
n5:
cmp byte [rdi], 0x05
je b6
jmp n6
b6: or rbx, 32
n6:

hlt
