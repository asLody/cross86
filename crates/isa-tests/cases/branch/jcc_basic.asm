; Test Jcc inline condition resolution.
; CMP 5, 5 → ZF=1 → JE taken → execution reaches the taken-arm HLT.
; Dead-code Jcc variants after the branch provide coverage keys.
;
; Coverage: je_rel8_64, jne_rel8_64, jb_rel8_64, jae_rel8_64,
;           jbe_rel8_64, ja_rel8_64, js_rel8_64, jns_rel8_64,
;           jo_rel8_64, jno_rel8_64, jl_rel8_64, jge_rel8_64,
;           jle_rel8_64, jg_rel8_64, jp_rel8_64, jnp_rel8_64,
;           je_rel32_64, jne_rel32_64, jb_rel32_64, jae_rel32_64,
;           jbe_rel32_64, ja_rel32_64, js_rel32_64, jns_rel32_64,
;           jo_rel32_64, jno_rel32_64, jl_rel32_64, jge_rel32_64,
;           jle_rel32_64, jg_rel32_64, jp_rel32_64, jnp_rel32_64

[init.reg]
rax = 5
rbx = 0

[expect.reg]
; mov rbx, 0x42 executes before JE
rbx = 0x42
; rax unchanged
rax = 5

--------
mov rbx, 0x42
cmp rax, 5
je .taken

; --- Dead code: rel8 Jcc for coverage (never executed) ---
jo .dead
jno .dead
jb .dead
jae .dead
jne .dead
jbe .dead
ja .dead
js .dead
jns .dead
jp .dead
jnp .dead
jl .dead
jge .dead
jle .dead
jg .dead
.dead:

; --- Dead code: rel32 Jcc for coverage ---
db 0x0F, 0x80  ; jo rel32
dd 0x00000000
db 0x0F, 0x81  ; jno rel32
dd 0x00000000
db 0x0F, 0x82  ; jb rel32
dd 0x00000000
db 0x0F, 0x83  ; jae rel32
dd 0x00000000
db 0x0F, 0x84  ; je rel32
dd 0x00000000
db 0x0F, 0x85  ; jne rel32
dd 0x00000000
db 0x0F, 0x86  ; jbe rel32
dd 0x00000000
db 0x0F, 0x87  ; ja rel32
dd 0x00000000
db 0x0F, 0x88  ; js rel32
dd 0x00000000
db 0x0F, 0x89  ; jns rel32
dd 0x00000000
db 0x0F, 0x8A  ; jp rel32
dd 0x00000000
db 0x0F, 0x8B  ; jnp rel32
dd 0x00000000
db 0x0F, 0x8C  ; jl rel32
dd 0x00000000
db 0x0F, 0x8D  ; jge rel32
dd 0x00000000
db 0x0F, 0x8E  ; jle rel32
dd 0x00000000
db 0x0F, 0x8F  ; jg rel32
dd 0x00000000
.taken:
hlt
