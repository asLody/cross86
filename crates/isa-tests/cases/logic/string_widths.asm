; Decode coverage for newly added scalar string-op widths.
; Covers: movsw_m16_m16, movsd_m32_m32,
;         lodsb_al_m8, lodsw_ax_m16, lodsd_eax_m32, lodsq_rax_m64,
;         stosw_m16_ax, stosd_m32_eax,
;         cmpsw_m16_m16, cmpsd_m32_m32, cmpsq_m64_m64,
;         scasw_ax_m16, scasd_eax_m32, scasq_rax_m64

@exit trap

--------
hlt

movsw
movsd
lodsb
lodsw
lodsd
lodsq
stosw
stosd
cmpsw
cmpsd
cmpsq
scasw
scasd
scasq
