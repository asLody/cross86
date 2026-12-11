; LOCK ARPL must #UD.

@guest_mode x86

[expect.fault]
signal = sigill
rip = 0

--------
db 0xF0, 0x66, 0x63, 0xC8
hlt
