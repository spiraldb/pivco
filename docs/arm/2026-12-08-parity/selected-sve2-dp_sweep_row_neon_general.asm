000000000005a580 <pivco::simd::neon::dp_sweep_row_neon_general>:
   5a580:	d101c3ff 	sub	sp, sp, #0x70
   5a584:	a9017bfd 	stp	x29, x30, [sp, #16]
   5a588:	f90013fb 	str	x27, [sp, #32]
   5a58c:	a90367fa 	stp	x26, x25, [sp, #48]
   5a590:	a9045ff8 	stp	x24, x23, [sp, #64]
   5a594:	a90557f6 	stp	x22, x21, [sp, #80]
   5a598:	a9064ff4 	stp	x20, x19, [sp, #96]
   5a59c:	910043fd 	add	x29, sp, #0x10
   5a5a0:	aa0403f3 	mov	x19, x4
   5a5a4:	eb03009f 	cmp	x4, x3
   5a5a8:	540017e2 	b.cs	5a8a4 <pivco::simd::neon::dp_sweep_row_neon_general+0x324>  // b.hs, b.nlast
   5a5ac:	91000679 	add	x25, x19, #0x1
   5a5b0:	aa0203f6 	mov	x22, x2
   5a5b4:	aa0703f4 	mov	x20, x7
   5a5b8:	aa0603f8 	mov	x24, x6
   5a5bc:	aa0503f5 	mov	x21, x5
   5a5c0:	aa0003f7 	mov	x23, x0
   5a5c4:	d37ffb22 	lsl	x2, x25, #1
   5a5c8:	aa1603e0 	mov	x0, x22
   5a5cc:	2a1f03e1 	mov	w1, wzr
   5a5d0:	3d8003e0 	str	q0, [sp]
   5a5d4:	97fed7c7 	bl	104f0 <memset@plt>
   5a5d8:	3dc003f6 	ldr	q22, [sp]
   5a5dc:	b4001558 	cbz	x24, 5a884 <pivco::simd::neon::dp_sweep_row_neon_general+0x304>
   5a5e0:	f94043a8 	ldr	x8, [x29, #128]
   5a5e4:	a946a7a1 	ldp	x1, x9, [x29, #104]
   5a5e8:	f94033aa 	ldr	x10, [x29, #96]
   5a5ec:	4e0406c0 	dup	v0.4s, v22.s[0]
   5a5f0:	8b1306d0 	add	x16, x22, x19, lsl #1
   5a5f4:	6f03d7e1 	mvni	v1.4s, #0x7f, msl #16
   5a5f8:	8b180eab 	add	x11, x21, x24, lsl #3
   5a5fc:	d37ef66c 	lsl	x12, x19, #2
   5a600:	d10032ef 	sub	x15, x23, #0xc
   5a604:	d1003a10 	sub	x16, x16, #0xe
   5a608:	52800031 	mov	w17, #0x1                   	// #1
   5a60c:	d37ef50d 	lsl	x13, x8, #2
   5a610:	d100312e 	sub	x14, x9, #0xc
   5a614:	14000005 	b	5a628 <pivco::simd::neon::dp_sweep_row_neon_general+0xa8>
   5a618:	d503201f 	nop
   5a61c:	d503201f 	nop
   5a620:	eb0b02bf 	cmp	x21, x11
   5a624:	54001300 	b.eq	5a884 <pivco::simd::neon::dp_sweep_row_neon_general+0x304>  // b.none
   5a628:	f84086a0 	ldr	x0, [x21], #8
   5a62c:	eb14001f 	cmp	x0, x20
   5a630:	54ffff88 	b.hi	5a620 <pivco::simd::neon::dp_sweep_row_neon_general+0xa0>  // b.pmore
   5a634:	51000412 	sub	w18, w0, #0x1
   5a638:	9ad22232 	lsl	x18, x17, x18
   5a63c:	eb12027f 	cmp	x19, x18
   5a640:	54ffff03 	b.cc	5a620 <pivco::simd::neon::dp_sweep_row_neon_general+0xa0>  // b.lo, b.ul, b.last
   5a644:	eb01001f 	cmp	x0, x1
   5a648:	540013c2 	b.cs	5a8c0 <pivco::simd::neon::dp_sweep_row_neon_general+0x340>  // b.hs, b.nlast
   5a64c:	bc607942 	ldr	s2, [x10, x0, lsl #2]
   5a650:	92400c02 	and	x2, x0, #0xf
   5a654:	cb120323 	sub	x3, x25, x18
   5a658:	1ac22222 	lsl	w2, w17, w2
   5a65c:	4e020c43 	dup	v3.8h, w2
   5a660:	f100207f 	cmp	x3, #0x8
   5a664:	54000603 	b.cc	5a724 <pivco::simd::neon::dp_sweep_row_neon_general+0x1a4>  // b.lo, b.ul, b.last
   5a668:	9b007da4 	mul	x4, x13, x0
   5a66c:	cb1209c5 	sub	x5, x14, x18, lsl #2
   5a670:	cb1209e6 	sub	x6, x15, x18, lsl #2
   5a674:	cb1207e7 	neg	x7, x18, lsl #1
   5a678:	d10072fa 	sub	x26, x23, #0x1c
   5a67c:	aa1003f8 	mov	x24, x16
   5a680:	8b0c00db 	add	x27, x6, x12
   5a684:	3ce76b12 	ldr	q18, [x24, x7]
   5a688:	3dc00313 	ldr	q19, [x24]
   5a68c:	d1002063 	sub	x3, x3, #0x8
   5a690:	d10080c6 	sub	x6, x6, #0x20
   5a694:	ad7f9764 	ldp	q4, q5, [x27, #-16]
   5a698:	8b0c00bb 	add	x27, x5, x12
   5a69c:	d10080a5 	sub	x5, x5, #0x20
   5a6a0:	8b04037b 	add	x27, x27, x4
   5a6a4:	ad7f9f66 	ldp	q6, q7, [x27, #-16]
   5a6a8:	8b0c035b 	add	x27, x26, x12
   5a6ac:	d100835a 	sub	x26, x26, #0x20
   5a6b0:	4f8290e7 	fmul	v7.4s, v7.4s, v2.s[0]
   5a6b4:	ad404770 	ldp	q16, q17, [x27]
   5a6b8:	6ea1e495 	fcmgt	v21.4s, v4.4s, v1.4s
   5a6bc:	4f8290c6 	fmul	v6.4s, v6.4s, v2.s[0]
   5a6c0:	4e27d4a7 	fadd	v7.4s, v5.4s, v7.4s
   5a6c4:	4e26d486 	fadd	v6.4s, v4.4s, v6.4s
   5a6c8:	6ea4e424 	fcmgt	v4.4s, v1.4s, v4.4s
   5a6cc:	4e27d407 	fadd	v7.4s, v0.4s, v7.4s
   5a6d0:	4e26d406 	fadd	v6.4s, v0.4s, v6.4s
   5a6d4:	4eb51c84 	orr	v4.16b, v4.16b, v21.16b
   5a6d8:	6ea1e4b5 	fcmgt	v21.4s, v5.4s, v1.4s
   5a6dc:	6ea5e425 	fcmgt	v5.4s, v1.4s, v5.4s
   5a6e0:	6ea6e614 	fcmgt	v20.4s, v16.4s, v6.4s
   5a6e4:	4eb51ca5 	orr	v5.16b, v5.16b, v21.16b
   5a6e8:	4e341c84 	and	v4.16b, v4.16b, v20.16b
   5a6ec:	6ea7e634 	fcmgt	v20.4s, v17.4s, v7.4s
   5a6f0:	4e341ca5 	and	v5.16b, v5.16b, v20.16b
   5a6f4:	6ee41e06 	bif	v6.16b, v16.16b, v4.16b
   5a6f8:	4e451884 	uzp1	v4.8h, v4.8h, v5.8h
   5a6fc:	6ee51e27 	bif	v7.16b, v17.16b, v5.16b
   5a700:	4ea31e45 	orr	v5.16b, v18.16b, v3.16b
   5a704:	4f1f5484 	shl	v4.8h, v4.8h, #15
   5a708:	4e60a884 	cmlt	v4.8h, v4.8h, #0
   5a70c:	6e731ca4 	bsl	v4.16b, v5.16b, v19.16b
   5a710:	ad001f66 	stp	q6, q7, [x27]
   5a714:	3d800304 	str	q4, [x24]
   5a718:	d1004318 	sub	x24, x24, #0x10
   5a71c:	f1001c7f 	cmp	x3, #0x7
   5a720:	54fffb08 	b.hi	5a680 <pivco::simd::neon::dp_sweep_row_neon_general+0x100>  // b.pmore
   5a724:	9b087c00 	mul	x0, x0, x8
   5a728:	8b000920 	add	x0, x9, x0, lsl #2
   5a72c:	f1000c7f 	cmp	x3, #0x3
   5a730:	54000349 	b.ls	5a798 <pivco::simd::neon::dp_sweep_row_neon_general+0x218>  // b.plast
   5a734:	d1001063 	sub	x3, x3, #0x4
   5a738:	d37ef464 	lsl	x4, x3, #2
   5a73c:	d37ff866 	lsl	x6, x3, #1
   5a740:	3ce46805 	ldr	q5, [x0, x4]
   5a744:	3ce46ae4 	ldr	q4, [x23, x4]
   5a748:	8b120064 	add	x4, x3, x18
   5a74c:	fc666ac7 	ldr	d7, [x22, x6]
   5a750:	8b040ae5 	add	x5, x23, x4, lsl #2
   5a754:	8b0406c4 	add	x4, x22, x4, lsl #1
   5a758:	3dc000a6 	ldr	q6, [x5]
   5a75c:	fd400090 	ldr	d16, [x4]
   5a760:	4f8290a5 	fmul	v5.4s, v5.4s, v2.s[0]
   5a764:	6ea1e492 	fcmgt	v18.4s, v4.4s, v1.4s
   5a768:	0ea31ce3 	orr	v3.8b, v7.8b, v3.8b
   5a76c:	4e25d485 	fadd	v5.4s, v4.4s, v5.4s
   5a770:	6ea4e424 	fcmgt	v4.4s, v1.4s, v4.4s
   5a774:	4e25d405 	fadd	v5.4s, v0.4s, v5.4s
   5a778:	04f23c84 	nbsl	z4.d, z4.d, z18.d, z4.d
   5a77c:	6ea5e4d1 	fcmgt	v17.4s, v6.4s, v5.4s
   5a780:	4ef11c84 	orn	v4.16b, v4.16b, v17.16b
   5a784:	0e612891 	xtn	v17.4h, v4.4s
   5a788:	6e651cc4 	bsl	v4.16b, v6.16b, v5.16b
   5a78c:	2eb11e03 	bit	v3.8b, v16.8b, v17.8b
   5a790:	3d8000a4 	str	q4, [x5]
   5a794:	fd000083 	str	d3, [x4]
   5a798:	f1000c7f 	cmp	x3, #0x3
   5a79c:	54000263 	b.cc	5a7e8 <pivco::simd::neon::dp_sweep_row_neon_general+0x268>  // b.lo, b.ul, b.last
   5a7a0:	bd400ae3 	ldr	s3, [x23, #8]
   5a7a4:	1e260063 	fmov	w3, s3
   5a7a8:	53177863 	ubfx	w3, w3, #23, #8
   5a7ac:	7103f87f 	cmp	w3, #0xfe
   5a7b0:	54000228 	b.hi	5a7f4 <pivco::simd::neon::dp_sweep_row_neon_general+0x274>  // b.pmore
   5a7b4:	bd400804 	ldr	s4, [x0, #8]
   5a7b8:	91000a43 	add	x3, x18, #0x2
   5a7bc:	1e240844 	fmul	s4, s2, s4
   5a7c0:	1e242863 	fadd	s3, s3, s4
   5a7c4:	bc637ae4 	ldr	s4, [x23, x3, lsl #2]
   5a7c8:	1e232ac3 	fadd	s3, s22, s3
   5a7cc:	1e242060 	fcmp	s3, s4
   5a7d0:	54000125 	b.pl	5a7f4 <pivco::simd::neon::dp_sweep_row_neon_general+0x274>  // b.nfrst
   5a7d4:	79400ac4 	ldrh	w4, [x22, #4]
   5a7d8:	bc237ae3 	str	s3, [x23, x3, lsl #2]
   5a7dc:	2a020084 	orr	w4, w4, w2
   5a7e0:	78237ac4 	strh	w4, [x22, x3, lsl #1]
   5a7e4:	14000004 	b	5a7f4 <pivco::simd::neon::dp_sweep_row_neon_general+0x274>
   5a7e8:	b4fff1c3 	cbz	x3, 5a620 <pivco::simd::neon::dp_sweep_row_neon_general+0xa0>
   5a7ec:	f100087f 	cmp	x3, #0x2
   5a7f0:	54000281 	b.ne	5a840 <pivco::simd::neon::dp_sweep_row_neon_general+0x2c0>  // b.any
   5a7f4:	bd4006e3 	ldr	s3, [x23, #4]
   5a7f8:	1e260063 	fmov	w3, s3
   5a7fc:	53177863 	ubfx	w3, w3, #23, #8
   5a800:	7103f87f 	cmp	w3, #0xfe
   5a804:	540001e8 	b.hi	5a840 <pivco::simd::neon::dp_sweep_row_neon_general+0x2c0>  // b.pmore
   5a808:	bd400404 	ldr	s4, [x0, #4]
   5a80c:	91000643 	add	x3, x18, #0x1
   5a810:	1e240844 	fmul	s4, s2, s4
   5a814:	1e242863 	fadd	s3, s3, s4
   5a818:	bc637ae4 	ldr	s4, [x23, x3, lsl #2]
   5a81c:	1e232ac3 	fadd	s3, s22, s3
   5a820:	1e242060 	fcmp	s3, s4
   5a824:	540000e5 	b.pl	5a840 <pivco::simd::neon::dp_sweep_row_neon_general+0x2c0>  // b.nfrst
   5a828:	794006c4 	ldrh	w4, [x22, #2]
   5a82c:	bc237ae3 	str	s3, [x23, x3, lsl #2]
   5a830:	2a020084 	orr	w4, w4, w2
   5a834:	78237ac4 	strh	w4, [x22, x3, lsl #1]
   5a838:	d503201f 	nop
   5a83c:	d503201f 	nop
   5a840:	bd4002e3 	ldr	s3, [x23]
   5a844:	1e260063 	fmov	w3, s3
   5a848:	53177863 	ubfx	w3, w3, #23, #8
   5a84c:	7103f87f 	cmp	w3, #0xfe
   5a850:	54ffee88 	b.hi	5a620 <pivco::simd::neon::dp_sweep_row_neon_general+0xa0>  // b.pmore
   5a854:	bd400004 	ldr	s4, [x0]
   5a858:	1e240842 	fmul	s2, s2, s4
   5a85c:	1e222862 	fadd	s2, s3, s2
   5a860:	bc727ae3 	ldr	s3, [x23, x18, lsl #2]
   5a864:	1e222ac2 	fadd	s2, s22, s2
   5a868:	1e232040 	fcmp	s2, s3
   5a86c:	54ffeda5 	b.pl	5a620 <pivco::simd::neon::dp_sweep_row_neon_general+0xa0>  // b.nfrst
   5a870:	794002c0 	ldrh	w0, [x22]
   5a874:	bc327ae2 	str	s2, [x23, x18, lsl #2]
   5a878:	2a020000 	orr	w0, w0, w2
   5a87c:	78327ac0 	strh	w0, [x22, x18, lsl #1]
   5a880:	17ffff68 	b	5a620 <pivco::simd::neon::dp_sweep_row_neon_general+0xa0>
   5a884:	a9464ff4 	ldp	x20, x19, [sp, #96]
   5a888:	a94557f6 	ldp	x22, x21, [sp, #80]
   5a88c:	a9445ff8 	ldp	x24, x23, [sp, #64]
   5a890:	a94367fa 	ldp	x26, x25, [sp, #48]
   5a894:	f94013fb 	ldr	x27, [sp, #32]
   5a898:	a9417bfd 	ldp	x29, x30, [sp, #16]
   5a89c:	9101c3ff 	add	sp, sp, #0x70
   5a8a0:	d65f03c0 	ret
   5a8a4:	b0000588 	adrp	x8, 10b000 <anon.6e549f948b15864436b17a0940cbd00b.1.llvm.7644018542809745137+0x440>
   5a8a8:	9126e108 	add	x8, x8, #0x9b8
   5a8ac:	aa1f03e0 	mov	x0, xzr
   5a8b0:	aa1303e1 	mov	x1, x19
   5a8b4:	aa0303e2 	mov	x2, x3
   5a8b8:	aa0803e3 	mov	x3, x8
   5a8bc:	97fef107 	bl	16cd8 <core::slice::index::slice_index_fail>
   5a8c0:	b0000582 	adrp	x2, 10b000 <anon.6e549f948b15864436b17a0940cbd00b.1.llvm.7644018542809745137+0x440>
   5a8c4:	91274042 	add	x2, x2, #0x9d0
   5a8c8:	97fef09d 	bl	16b3c <core::panicking::panic_bounds_check>
   5a8cc:	d503201f 	nop
   5a8d0:	d503201f 	nop
   5a8d4:	d503201f 	nop
   5a8d8:	d503201f 	nop
   5a8dc:	d503201f 	nop