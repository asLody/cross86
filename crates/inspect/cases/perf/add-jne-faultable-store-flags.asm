; Perf shape from PyLong_FromLong hot path:
; add sets flags, JNE consumes only ZF, and the fallthrough reaches a faultable
; store before TEST overwrites flags. This exposes whether PF/AF are eagerly
; flushed on the hot fallthrough solely for fault recovery.

add eax, 1
jne cold
mov qword [rdi], 1
test rbx, rbx
jne cold
mov [rdi+8], rax
ret

cold:
ret
