; Unaligned/overlap REP MOVS coverage for the plain-body bulk path.

[profile]
tso_mode = relaxed

[init.map]
0x10000000 = rw, 8192

[init.mem]
0x10000013 = 03 0a 11 18 1f 26 2d 34 3b 42 49 50 57 5e 65 6c
0x10000023 = 73 7a 81 88 8f 96 9d a4 ab b2 b9 c0 c7 ce d5 dc
0x10000033 = e3 ea f1 f8 ff 06 0d 14 1b 22 29 30 37 3e 45 4c
0x10000043 = 53 5a 61 68 6f 76 7d 84 8b 92 99 a0 a7 ae b5 bc
0x10000053 = c3 ca d1 d8 df e6 ed f4 fb 02 09 10 17
0x10000413 = 11 22 33 44 55 66 77 88
0x10000503 = 05 10 1b 26 31 3c 47 52 5d 68 73 7e 89 94 9f aa
0x10000513 = b5 c0 cb d6 e1 ec f7 02
0x10000601 = a1 a2 a3 a4 a5
0x10000700 = 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f
0x10000710 = 40 41 42 43
0x10000801 = 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f
0x10000811 = 50 51 52 53 54 55 56 57
0x10000ff1 = 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f
0x10001001 = a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af
0x10001011 = b0 b1 b2 b3 b4 b5 b6 b7

[init.reg]
r15 = 0x10000000

[expect.reg]
rcx = 0
rsi = 0x10000819
rdi = 0x10000859

[expect.mem]
0x10000209 = 03 0a 11 18 1f 26 2d 34 3b 42 49 50 57 5e 65 6c
0x10000219 = 73 7a 81 88 8f 96 9d a4 ab b2 b9 c0 c7 ce d5 dc
0x10000229 = e3 ea f1 f8 ff 06 0d 14 1b 22 29 30 37 3e 45 4c
0x10000239 = 53 5a 61 68 6f 76 7d 84 8b 92 99 a0 a7 ae b5 bc
0x10000249 = c3 ca d1 d8 df e6 ed f4 fb 02 09 10 17
0x1000041b = 11 22 33 44 55 66 77 88 11 22 33 44 55 66 77 88
0x1000042b = 11 22 33 44 55 66 77 88 11 22 33 44 55 66 77 88
0x10000500 = 05 10 1b 26 31 3c 47 52 5d 68 73 7e 89 94 9f aa
0x10000510 = b5 c0 cb d6 e1 ec f7 02 ec f7 02
0x10000633 = a1 a2 a3 a4 a5
0x10000750 = 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f
0x10000760 = 40 41 42 43
0x10000841 = 40 41 42 43 44 45 46 47 48 49 4a 4b 4c 4d 4e 4f
0x10000851 = 50 51 52 53 54 55 56 57
0x10001100 = 90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f
0x10001110 = a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 aa ab ac ad ae af
0x10001120 = b0 b1 b2 b3 b4 b5 b6 b7
--------
cld

; A: long forward copy, src%16=3, dst%16=9, mutually misaligned
mov rsi, r15
add rsi, 0x13
mov rdi, r15
add rdi, 0x209
mov rcx, 77
rep movsb

; B: forward overlap, dst = src+8, count 32 (pattern replication)
mov rsi, r15
add rsi, 0x413
mov rdi, r15
add rdi, 0x41b
mov rcx, 32
rep movsb

; C: forward overlap, dst = src-3, count 24
mov rsi, r15
add rsi, 0x503
mov rdi, r15
add rdi, 0x500
mov rcx, 24
rep movsb

; D: zero count is a no-op
mov rsi, r15
mov rdi, r15
xor rcx, rcx
rep movsb

; E: short misaligned copy below one chunk
mov rsi, r15
add rsi, 0x601
mov rdi, r15
add rdi, 0x633
mov rcx, 5
rep movsb

; H: source crosses a page boundary mid-copy (both pages mapped)
mov rsi, r15
add rsi, 0xff1
mov rdi, r15
add rdi, 0x1100
mov rcx, 40
rep movsb

; F: backward copy with DF=1, misaligned
std
mov rsi, r15
add rsi, 0x713
mov rdi, r15
add rdi, 0x763
mov rcx, 20
rep movsb
cld

; G: rep movsq with misaligned pointers
mov rsi, r15
add rsi, 0x801
mov rdi, r15
add rdi, 0x841
mov rcx, 3
rep movsq

hlt
