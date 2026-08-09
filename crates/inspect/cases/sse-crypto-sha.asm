features = SHA

--------
sha1nexte xmm1, xmm2
sha1msg1 xmm3, xmm4
sha1msg2 xmm5, xmm6
sha1rnds4 xmm7, xmm8, 3
sha256rnds2 xmm9, xmm10
sha256msg1 xmm11, xmm12
sha256msg2 xmm13, xmm14
sha1rnds4 xmm15, [rax], 0
sha1rnds4 xmm1, [rax + 0x10], 0x83
sha256rnds2 xmm2, [rax + 0x20]
