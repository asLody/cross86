; An accessible but undefined opcode must raise #UD at its first byte.

[expect.fault]
signal = sigill
rip = 0

--------
db 0x0F, 0x0C, 0x00
hlt
