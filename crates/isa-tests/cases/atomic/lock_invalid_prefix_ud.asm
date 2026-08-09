; Invalid LOCK prefixes must #UD instead of executing the underlying instruction.

[expect.fault]
signal = sigill
rip = 0

--------
db 0xF0, 0x89, 0xD8   ; lock mov eax, ebx
hlt
