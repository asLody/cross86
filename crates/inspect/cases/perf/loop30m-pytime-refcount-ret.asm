bits 64

; Shape extracted from the hot PyTime_AsSecondsDouble return tail.
; It models a freelist unlink, refcount decrement, two cold branches, then RET.

mov rdi, 0x100000
mov rsi, [rdi+0x8]
mov [rdi], rsi
mov edx, [rdi]
mov [rdi+0x8], rdi
sub edx, 1
mov [rdi], edx
test rsi, rsi
je done
test edx, edx
je done
ret
done:
hlt
