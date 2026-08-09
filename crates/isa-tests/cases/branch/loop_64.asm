; Test 64-bit LOOP/JRCXZ decode coverage.
; Covers the directly encodable 64-bit forms in NASM.

@exit trap

--------
hlt

loop .loop_cov
.loop_cov:
loope .loope_cov
.loope_cov:
loopne .loopne_cov
.loopne_cov:
jrcxz .jrcxz_cov
.jrcxz_cov:
