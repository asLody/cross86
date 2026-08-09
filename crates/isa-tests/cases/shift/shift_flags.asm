; Test SHLD/SHRD flag edge cases.
;
; Covers:
;   - OF-only live for SHLD/SHRD count=1 (imm8 and CL)
;   - CL == 0 preserving CF/OF/PF/SF and the destination value

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[expect.reg]
rdi = 0x10000000

[expect.mem]
0x10000000 = 01 01 01 01
0x1000000A = 01 01 01 01 34 12 01 01 01 01 34 12

--------
; OF-only live, immediate count = 1.
mov ax, 0x4000
mov bx, 0x0000
shld ax, bx, 1
seto byte [rdi + 0]

mov ax, 0x8000
mov bx, 0x0000
shrd ax, bx, 1
seto byte [rdi + 1]

; OF-only live, CL count = 1.
mov ecx, 1
mov ax, 0x4000
mov bx, 0x0000
shld ax, bx, cl
seto byte [rdi + 2]

mov ecx, 1
mov ax, 0x8000
mov bx, 0x0000
shrd ax, bx, cl
seto byte [rdi + 3]

; CL == 0 must preserve flags and value.
mov eax, 0x7FFFFFFF
add eax, 1
stc
mov ax, 0x1234
mov bx, 0xABCD
mov ecx, 0
shld ax, bx, cl
setc byte [rdi + 10]
seto byte [rdi + 11]
setp byte [rdi + 12]
sets byte [rdi + 13]
mov word [rdi + 14], ax

mov eax, 0x7FFFFFFF
add eax, 1
stc
mov ax, 0x1234
mov bx, 0xABCD
mov ecx, 0
shrd ax, bx, cl
setc byte [rdi + 16]
seto byte [rdi + 17]
setp byte [rdi + 18]
sets byte [rdi + 19]
mov word [rdi + 20], ax

hlt
