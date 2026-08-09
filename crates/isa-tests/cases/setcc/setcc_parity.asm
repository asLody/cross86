; Test SETP and SETNP with values of known parity.
;
; test al, al sets PF based on result parity:
;   0x00 (0 bits set) → even parity → PF=1
;   0xFF (8 bits set) → even parity → PF=1
;   0x01 (1 bit set)  → odd parity  → PF=0
;   0x03 (2 bits set) → even parity → PF=1

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[expect.mem]
; 0x00: setp=1, setnp=0
; 0xFF: setp=1, setnp=0
; 0x01: setp=0, setnp=1
; 0x03: setp=1, setnp=0
0x10000000 = 01 00 01 00 00 01 01 00

--------
; 0x00 → even parity → PF=1
mov al, 0x00
test al, al
setp   byte [rdi + 0]
setnp  byte [rdi + 1]

; 0xFF → even parity → PF=1
mov al, 0xFF
test al, al
setp   byte [rdi + 2]
setnp  byte [rdi + 3]

; 0x01 → odd parity → PF=0
mov al, 0x01
test al, al
setp   byte [rdi + 4]
setnp  byte [rdi + 5]

; 0x03 → even parity → PF=1
mov al, 0x03
test al, al
setp   byte [rdi + 6]
setnp  byte [rdi + 7]

hlt
