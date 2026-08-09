--------
test rax, rax
sete cl
setne dl
hlt
--------
cmp rax, rbx
setl cl
setge dl
hlt
--------
cmp rax, rbx
cmovl rcx, rdx
cmovge rsi, rdi
hlt
