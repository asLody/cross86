; Test rotate CL/imm flag edge cases.
;
; Covers:
;   - OF-only live paths for rol/ror/rcl/rcr ... , cl
;   - CL == 0 no-op behavior for rcl/rcr variable-count forms
;   - full-cycle 8/16-bit rol/ror still updating CF when masked count != 0
;   - effective-count == 0 no-op behavior for 8/16-bit rcl/rcr
;   - immediate full-cycle 8/16-bit rol/ror updating CF

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[expect.reg]
rdi = 0x10000000
rdx = 0x0000000011223344
r8  = 0x0123456789ABCDEF

[expect.mem]
0x10000000 = 01 01 01 01
0x1000000A = 00 80 00 34 12 01 01 80 01 01 34 12 01 01 44 33 22 11 01 01 EF CD AB 89 67 45 23 01 00 A4 00 AA 55
0x10000030 = 01 01 01 00 00 00 00 00 00 00 01 01 00 00 00 00 00 00 00 80

--------
; OF-only live: rol/ror/rcl/rcr ... , cl must still patch OF.
mov ecx, 1
mov eax, 0x80000000
rol eax, cl
seto byte [rdi + 0]

mov ecx, 1
mov eax, 1
ror eax, cl
seto byte [rdi + 1]

stc
mov ecx, 1
mov al, 0x40
rcl al, cl
seto byte [rdi + 2]

stc
mov ecx, 1
mov ax, 1
rcr ax, cl
seto byte [rdi + 3]

; Full-cycle 8/16-bit ROL/ROR keep the value but still use the nonzero masked count.
; CF is updated from the result; OF is undefined and intentionally not checked.
mov eax, 0x7FFFFFFF
add eax, 1
stc
mov bl, 0x80
mov ecx, 8
rol bl, cl
setc byte [rdi + 10]
mov byte [rdi + 11], bl

mov eax, 0x7FFFFFFF
add eax, 1
stc
mov ax, 0x1234
mov ecx, 16
ror ax, cl
setc byte [rdi + 12]
mov word [rdi + 13], ax

; Effective-count == 0 via CL must preserve value and flags for through-carry rotates.
mov eax, 0x7FFFFFFF
add eax, 1
stc
mov bl, 0x80
mov ecx, 9
rcl bl, cl
setc byte [rdi + 15]
seto byte [rdi + 16]
mov byte [rdi + 17], bl

mov eax, 0x7FFFFFFF
add eax, 1
stc
mov ax, 0x1234
mov ecx, 17
rcr ax, cl
setc byte [rdi + 18]
seto byte [rdi + 19]
mov word [rdi + 20], ax

; CL == 0 must be a true no-op for 32/64-bit through-carry rotates as well.
mov eax, 0x7FFFFFFF
add eax, 1
stc
mov edx, 0x11223344
mov ecx, 0
rcl edx, cl
setc byte [rdi + 22]
seto byte [rdi + 23]
mov dword [rdi + 24], edx

mov eax, 0x7FFFFFFF
add eax, 1
stc
mov r8, 0x0123456789ABCDEF
mov ecx, 0
rcr r8, cl
setc byte [rdi + 28]
seto byte [rdi + 29]
mov qword [rdi + 30], r8

; Immediate full-cycle 8/16-bit ROL/ROR should also update CF.
mov eax, 0x7FFFFFFF
add eax, 1
stc
mov bl, 0xA4
rol bl, 8
setc byte [rdi + 38]
mov byte [rdi + 39], bl

mov eax, 0x7FFFFFFF
add eax, 1
stc
mov ax, 0x55AA
ror ax, 16
setc byte [rdi + 40]
mov word [rdi + 41], ax

; 64-bit through-carry count==1 must not accidentally treat the wraparound
; term as a variable shift by 64 on AArch64.
stc
mov r10, 0x8000000000000000
mov ecx, 1
rcl r10, cl
setc byte [rdi + 48]
seto byte [rdi + 49]
mov qword [rdi + 50], r10

stc
mov r11, 1
mov ecx, 1
rcr r11, cl
setc byte [rdi + 58]
seto byte [rdi + 59]
mov qword [rdi + 60], r11

hlt
