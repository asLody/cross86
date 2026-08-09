; Internal direct-branch target starts with a faultable load.
; Hot fallthrough must not checkpoint guest state just because a later
; direct branch can also reach the same local target.

mov rbx, rdi
mov r10, -1
mov r13, rsi
and r13, r10

target:
movsx r11, byte [rbx+r13+0x20]
test r11, r11
js done
lea rax, [r13+r13*4]
shr rsi, 5
lea r13, [rsi+rax+1]
and r13, r10
jmp target

done:
ret
