bits 64
call callee
setp al
hlt
callee:
test edx, edx
je .r
.r:
ret
