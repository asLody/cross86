; Widened unsigned comparisons must leave signed and overflowing cases narrow.

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 80 7f 00 80 ff 7f ff ff

[expect.reg]
r8 = 1
r9 = 1
r10 = 1
r11 = 1
r12 = 1
r13 = 1
r14 = 1
r15 = 1

--------
mov rsi, 0x10000000
movzx eax, byte [rsi]
movzx ecx, byte [rsi+1]
cmp al, cl
seta r8b
xor edx, edx
cmp al, cl
setl r9b
xor edx, edx
cmp al, cl
seto r10b
xor edx, edx
movzx eax, word [rsi+2]
movzx ecx, word [rsi+4]
cmp ax, cx
seta r11b
xor edx, edx
cmp ax, cx
setl r12b
xor edx, edx
cmp ax, cx
seto r13b
xor edx, edx
movzx eax, word [rsi+6]
cmp ax, 0xffff
sete r14b
xor edx, edx
mov rax, 0xdeadbeef00000080
cmp al, 0x80
sete r15b
xor edx, edx
hlt
