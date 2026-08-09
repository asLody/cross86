features = FLAGM LSE
--------
xor r8d, r8d
cmpxchg8b [rdi]
setz r8b
xor r9d, r9d
cmpxchg16b [rdi + 0x10]
setz r9b
xor eax, eax
hlt
