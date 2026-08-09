features = FLAGM LSE RCPC RCPC2

--------
cmp rax, 0x10
ja .taken
nop
.taken:
nop

--------
cmp rax, rbx
jbe .taken
nop
.taken:
nop

--------
test rdx, rdx
je .zero
nop
.zero:
nop

--------
test r8d, 0xff
jne .nonzero
nop
.nonzero:
nop

--------
inc rax
jne .nonzero
nop
.nonzero:
nop

--------
dec rcx
ja .above
nop
.above:
nop

--------
add rax, rbx
jb .carry
nop
.carry:
nop

--------
sub rax, rbx
jae .no_carry
nop
.no_carry:
nop

--------
cmp rax, rbx
seta cl
nop

--------
cmp rax, rbx
sbb rcx, rcx
nop

--------
test rax, rax
setp cl
nop

--------
add rax, 1
seto cl
nop
