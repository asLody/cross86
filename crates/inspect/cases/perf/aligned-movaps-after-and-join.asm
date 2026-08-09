--------
; Reduced from Python PyTime_AsSecondsDouble:
; both paths prove rax is 0x4000-aligned with `and rax, -0x4000`, then join
; before an aligned SSE store.
;
; Expected hot shape at the store:
;   add xTmp, x10, #0x10
;   str q16, [xTmp]
; It must not emit a dynamic 16-byte alignment check and #GP exit path.
test rdi, rdi
je cold
mov rax, rdi
and rax, -0x4000
test rsi, rsi
je join
ret

cold:
mov rax, rdi
and rax, -0x4000

join:
movaps [rax+0x10], xmm0
ret
