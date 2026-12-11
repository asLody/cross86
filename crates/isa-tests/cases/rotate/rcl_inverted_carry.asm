; RCL must use canonical x86 CF even when the incoming carry currently lives
; in inverted ARM64-C form after a SUB/CMP-class instruction.
;
; This catches the classic bug where `adc` is used for the count==1 path without
; first normalizing NZCV.C back to x86 CF.

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[expect.reg]
rdi = 0x10000000

[expect.mem]
0x10000000 = 01 00 01 00 00 01 00 00 00 00 01 00 00 00 00 00 00 00 00 01 00 00 00 00 00 00 00 00 11 22 33 44 55 66 77 88 01 00

--------
; 8-bit RCL by 1 with CF coming from SUB.
mov eax, 0
sub eax, 1
mov bl, 0
rcl bl, 1
mov byte [rdi + 0], bl
setc byte [rdi + 1]

; 16-bit RCL by 1 with CF coming from SUB.
mov eax, 0
sub eax, 1
mov dx, 0
rcl dx, 1
mov word [rdi + 2], dx
setc byte [rdi + 4]

; 32-bit RCL by 1 with CF coming from SUB.
mov eax, 0
sub eax, 1
mov eax, 0
rcl eax, 1
mov dword [rdi + 5], eax
setc byte [rdi + 9]

; 64-bit RCL by 1 with CF coming from SUB.
mov eax, 0
sub eax, 1
mov r8, 0
rcl r8, 1
mov qword [rdi + 10], r8
setc byte [rdi + 18]

; 64-bit RCL by CL==1 must also use canonical x86 CF.
mov eax, 0
sub eax, 1
mov ecx, 1
mov r9, 0
rcl r9, cl
mov qword [rdi + 19], r9
setc byte [rdi + 27]


; 64-bit RCL by CL==0 must preserve flags even when the incoming carry still
; lives in inverted ARM64-C form after SUB.
mov eax, 0
sub eax, 1
mov ecx, 0
mov r10, 0x8877665544332211
rcl r10, cl
mov qword [rdi + 28], r10
setc byte [rdi + 36]
seto byte [rdi + 37]

hlt
