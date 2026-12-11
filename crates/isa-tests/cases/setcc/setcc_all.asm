; Test all 14 SETcc conditions with three flag states.
; Results stored in memory to avoid register conflicts with CMP operands.
; Also covers NOP and PAUSE for coverage.
;
; State 1: CMP 5, 3  → CF=0, ZF=0, SF=0, OF=0 (positive result)
; State 2: CMP 3, 5  → CF=1, ZF=0, SF=1, OF=0 (negative result, borrow)
; State 3: CMP 5, 5  → CF=0, ZF=1, SF=0, OF=0 (equal)

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[expect.mem]
; --- State 1: CMP 5, 3 → CF=0, ZF=0, SF=0, OF=0 ---
; seto=0, setno=1, setb=0, setae=1, sete=0, setne=1, setbe=0
; seta=1, sets=0, setns=1, setl=0, setge=1, setle=0, setg=1
0x10000000 = 00 01 00 01 00 01 00 01 00 01 00 01 00 01

; --- State 2: CMP 3, 5 → CF=1, ZF=0, SF=1, OF=0 ---
; seto=0, setno=1, setb=1, setae=0, sete=0, setne=1, setbe=1
; seta=0, sets=1, setns=0, setl=1, setge=0, setle=1, setg=0
0x10000010 = 00 01 01 00 00 01 01 00 01 00 01 00 01 00

; --- State 3: CMP 5, 5 → CF=0, ZF=1, SF=0, OF=0 ---
; seto=0, setno=1, setb=0, setae=1, sete=1, setne=0, setbe=1
; seta=0, sets=0, setns=1, setl=0, setge=1, setle=1, setg=0
0x10000020 = 00 01 00 01 01 00 01 00 00 01 00 01 01 00

--------
nop
pause

; --- State 1: CMP 5, 3 ---
mov eax, 5
cmp eax, 3
seto   byte [rdi + 0x00]
setno  byte [rdi + 0x01]
setb   byte [rdi + 0x02]
setae  byte [rdi + 0x03]
sete   byte [rdi + 0x04]
setne  byte [rdi + 0x05]
setbe  byte [rdi + 0x06]
seta   byte [rdi + 0x07]
sets   byte [rdi + 0x08]
setns  byte [rdi + 0x09]
setl   byte [rdi + 0x0A]
setge  byte [rdi + 0x0B]
setle  byte [rdi + 0x0C]
setg   byte [rdi + 0x0D]

; --- State 2: CMP 3, 5 ---
mov eax, 3
cmp eax, 5
seto   byte [rdi + 0x10]
setno  byte [rdi + 0x11]
setb   byte [rdi + 0x12]
setae  byte [rdi + 0x13]
sete   byte [rdi + 0x14]
setne  byte [rdi + 0x15]
setbe  byte [rdi + 0x16]
seta   byte [rdi + 0x17]
sets   byte [rdi + 0x18]
setns  byte [rdi + 0x19]
setl   byte [rdi + 0x1A]
setge  byte [rdi + 0x1B]
setle  byte [rdi + 0x1C]
setg   byte [rdi + 0x1D]

; --- State 3: CMP 5, 5 ---
mov eax, 5
cmp eax, 5
seto   byte [rdi + 0x20]
setno  byte [rdi + 0x21]
setb   byte [rdi + 0x22]
setae  byte [rdi + 0x23]
sete   byte [rdi + 0x24]
setne  byte [rdi + 0x25]
setbe  byte [rdi + 0x26]
seta   byte [rdi + 0x27]
sets   byte [rdi + 0x28]
setns  byte [rdi + 0x29]
setl   byte [rdi + 0x2A]
setge  byte [rdi + 0x2B]
setle  byte [rdi + 0x2C]
setg   byte [rdi + 0x2D]

hlt
