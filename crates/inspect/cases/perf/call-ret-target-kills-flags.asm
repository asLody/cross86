bits 64
call callee
mov eax, 1
hlt
callee:
test edx, edx
je .r
.r:
ret
