bits 64
cmp byte [rsi+0xa], 0
je .hit
shl r9, 4
.hit:
test r13, r13
js .done
xor eax, eax
.done:
hlt
