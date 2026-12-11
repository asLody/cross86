; Test multiblock loop with conditional body (if-else inside loop).
; Counts odd and even values of rcx separately.
; rcx=6: iterations 6(even),5(odd),4(even),3(odd),2(even),1(odd)
; → rax (odd count) = 3, rbx (even count) = 3
;
; Exercises: backward JNZ, forward JZ, forward JMP — all internalized.
;
; Coverage: jnz_rel8_64, jz_rel8_64, jmp_rel8_64

[init.reg]
rcx = 6
rax = 0
rbx = 0

[expect.reg]
rcx = 0
rax = 3
rbx = 3

--------
.loop:
test rcx, 1
jz .even
inc rax
jmp .next
.even:
inc rbx
.next:
dec rcx
jnz .loop
hlt
