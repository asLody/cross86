features = LSE
--------
lea rsi, [rdi + rcx * 8 + 0x10]
cmpxchg16b [rsi + rdx * 8]
setz r8b
xor eax, eax
hlt
