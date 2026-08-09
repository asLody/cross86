bits 64
cmp byte [rsi+0xa], 0
je .hit
nop
.hit:
hlt
