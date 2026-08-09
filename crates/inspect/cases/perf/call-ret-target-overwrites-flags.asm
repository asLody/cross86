bits 64
call callee
xor eax, eax
hlt
callee:
test edx, edx
je .r
.r:
ret
