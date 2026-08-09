features = BMI1

--------
popcnt bx, r15w
popcnt ecx, dword [rsi]
popcnt rdx, qword [rsi + 8]

lzcnt r11w, r10w
lzcnt r13d, r12d
lzcnt r8, qword [rsi + 16]

tzcnt r14w, r9w
tzcnt r10d, dword [rsi + 24]
tzcnt r12, qword [rsi + 32]
hlt
