features = FLAGM
--------
cmpxchg8b [rdi]
setz r8b
setb r9b
xor eax, eax
cmpxchg16b [rdi + 0x10]
setz r10b
setb r11b
xor eax, eax
hlt
