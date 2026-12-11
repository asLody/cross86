; Test multiblock backward loop (DEC + JNZ internalized).
; Counts down rcx from 5 to 0, incrementing rax each iteration.
; JNZ backward branch is internalized within the block.
;
; Coverage: jnz_rel8_64

[init.reg]
rcx = 5
rax = 0

[expect.reg]
rcx = 0
rax = 5

--------
.loop:
inc rax
dec rcx
jnz .loop
hlt
