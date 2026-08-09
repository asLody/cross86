features = FLAGM
--------
stc
inc rcx
setc al
stc
dec qword [rax]
setc al
hlt
