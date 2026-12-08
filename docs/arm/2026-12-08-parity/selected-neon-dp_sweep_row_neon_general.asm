000000000005a320 <pivco::simd::neon::dp_sweep_row_neon_general>:
   5a320:	d101c3ff 	sub	sp, sp, #0x70
   5a324:	a9017bfd 	stp	x29, x30, [sp, #16]
   5a328:	f90013fb 	str	x27, [sp, #32]
   5a32c:	a90367fa 	stp	x26, x25, [sp, #48]
   5a330:	a9045ff8 	stp	x24, x23, [sp, #64]
   5a334:	a90557f6 	stp	x22, x21, [sp, #80]
   5a338:	a9064ff4 	stp	x20, x19, [sp, #96]
   5a33c:	910043fd 	add	x29, sp, #0x10
   5a340:	aa0403f3 	mov	x19, x4
   5a344:	eb03009f 	cmp	x4, x3
   5a348:	540017e2 	b.cs	5a644 <pivco::simd::neon::dp_sweep_row_neon_general+0x324>  // b.hs, b.nlast
   5a34c:	91000679 	add	x25, x19, #0x1
   5a350:	aa0203f6 	mov	x22, x2
   5a354:	aa0703f4 	mov	x20, x7
   5a358:	aa0603f8 	mov	x24, x6
   5a35c:	aa0503f5 	mov	x21, x5
   5a360:	aa0003f7 	mov	x23, x0
   5a364:	d37ffb22 	lsl	x2, x25, #1
   5a368:	aa1603e0 	mov	x0, x22
   5a36c:	2a1f03e1 	mov	w1, wzr
   5a370:	3d8003e0 	str	q0, [sp]
   5a374:	97fed85f 	bl	104f0 <memset@plt>
   5a378:	3dc003f6 	ldr	q22, [sp]
   5a37c:	b4001558 	cbz	x24, 5a624 <pivco::simd::neon::dp_sweep_row_neon_general+0x304>
   5a380:	f94043a8 	ldr	x8, [x29, #128]
   5a384:	a946a7a1 	ldp	x1, x9, [x29, #104]
   5a388:	f94033aa 	ldr	x10, [x29, #96]
   5a38c:	4e0406c0 	dup	v0.4s, v22.s[0]
   5a390:	8b1306d0 	add	x16, x22, x19, lsl #1
   5a394:	6f03d7e1 	mvni	v1.4s, #0x7f, msl #16
   5a398:	8b180eab 	add	x11, x21, x24, lsl #3
   5a39c:	d37ef66c 	lsl	x12, x19, #2
   5a3a0:	d10032ef 	sub	x15, x23, #0xc
   5a3a4:	d1003a10 	sub	x16, x16, #0xe
   5a3a8:	52800031 	mov	w17, #0x1                   	// #1
   5a3ac:	d37ef50d 	lsl	x13, x8, #2
   5a3b0:	d100312e 	sub	x14, x9, #0xc
   5a3b4:	14000005 	b	5a3c8 <pivco::simd::neon::dp_sweep_row_neon_general+0xa8>
   5a3b8:	d503201f 	nop
   5a3bc:	d503201f 	nop
   5a3c0:	eb0b02bf 	cmp	x21, x11
   5a3c4:	54001300 	b.eq	5a624 <pivco::simd::neon::dp_sweep_row_neon_general+0x304>  // b.none
   5a3c8:	f84086a0 	ldr	x0, [x21], #8
   5a3cc:	eb14001f 	cmp	x0, x20
   5a3d0:	54ffff88 	b.hi	5a3c0 <pivco::simd::neon::dp_sweep_row_neon_general+0xa0>  // b.pmore
   5a3d4:	51000412 	sub	w18, w0, #0x1
   5a3d8:	9ad22232 	lsl	x18, x17, x18
   5a3dc:	eb12027f 	cmp	x19, x18
   5a3e0:	54ffff03 	b.cc	5a3c0 <pivco::simd::neon::dp_sweep_row_neon_general+0xa0>  // b.lo, b.ul, b.last
   5a3e4:	eb01001f 	cmp	x0, x1
   5a3e8:	540013c2 	b.cs	5a660 <pivco::simd::neon::dp_sweep_row_neon_general+0x340>  // b.hs, b.nlast
   5a3ec:	bc607942 	ldr	s2, [x10, x0, lsl #2]
   5a3f0:	92400c02 	and	x2, x0, #0xf
   5a3f4:	cb120323 	sub	x3, x25, x18
   5a3f8:	1ac22222 	lsl	w2, w17, w2
   5a3fc:	4e020c43 	dup	v3.8h, w2
   5a400:	f100207f 	cmp	x3, #0x8
   5a404:	54000603 	b.cc	5a4c4 <pivco::simd::neon::dp_sweep_row_neon_general+0x1a4>  // b.lo, b.ul, b.last
   5a408:	9b007da4 	mul	x4, x13, x0
   5a40c:	cb1209c5 	sub	x5, x14, x18, lsl #2
   5a410:	cb1209e6 	sub	x6, x15, x18, lsl #2
   5a414:	cb1207e7 	neg	x7, x18, lsl #1
   5a418:	d10072fa 	sub	x26, x23, #0x1c
   5a41c:	aa1003f8 	mov	x24, x16
   5a420:	8b0c00db 	add	x27, x6, x12
   5a424:	3ce76b12 	ldr	q18, [x24, x7]
   5a428:	3dc00313 	ldr	q19, [x24]
   5a42c:	d1002063 	sub	x3, x3, #0x8
   5a430:	d10080c6 	sub	x6, x6, #0x20
   5a434:	ad7f9764 	ldp	q4, q5, [x27, #-16]
   5a438:	8b0c00bb 	add	x27, x5, x12
   5a43c:	d10080a5 	sub	x5, x5, #0x20
   5a440:	8b04037b 	add	x27, x27, x4
   5a444:	ad7f9f66 	ldp	q6, q7, [x27, #-16]
   5a448:	8b0c035b 	add	x27, x26, x12
   5a44c:	d100835a 	sub	x26, x26, #0x20
   5a450:	4f8290e7 	fmul	v7.4s, v7.4s, v2.s[0]
   5a454:	ad404770 	ldp	q16, q17, [x27]
   5a458:	6ea1e495 	fcmgt	v21.4s, v4.4s, v1.4s
   5a45c:	4f8290c6 	fmul	v6.4s, v6.4s, v2.s[0]
   5a460:	4e27d4a7 	fadd	v7.4s, v5.4s, v7.4s
   5a464:	4e26d486 	fadd	v6.4s, v4.4s, v6.4s
   5a468:	6ea4e424 	fcmgt	v4.4s, v1.4s, v4.4s
   5a46c:	4e27d407 	fadd	v7.4s, v0.4s, v7.4s
   5a470:	4e26d406 	fadd	v6.4s, v0.4s, v6.4s
   5a474:	4eb51c84 	orr	v4.16b, v4.16b, v21.16b
   5a478:	6ea1e4b5 	fcmgt	v21.4s, v5.4s, v1.4s
   5a47c:	6ea5e425 	fcmgt	v5.4s, v1.4s, v5.4s
   5a480:	6ea6e614 	fcmgt	v20.4s, v16.4s, v6.4s
   5a484:	4eb51ca5 	orr	v5.16b, v5.16b, v21.16b
   5a488:	4e341c84 	and	v4.16b, v4.16b, v20.16b
   5a48c:	6ea7e634 	fcmgt	v20.4s, v17.4s, v7.4s
   5a490:	4e341ca5 	and	v5.16b, v5.16b, v20.16b
   5a494:	6ee41e06 	bif	v6.16b, v16.16b, v4.16b
   5a498:	4e451884 	uzp1	v4.8h, v4.8h, v5.8h
   5a49c:	6ee51e27 	bif	v7.16b, v17.16b, v5.16b
   5a4a0:	4ea31e45 	orr	v5.16b, v18.16b, v3.16b
   5a4a4:	4f1f5484 	shl	v4.8h, v4.8h, #15
   5a4a8:	4e60a884 	cmlt	v4.8h, v4.8h, #0
   5a4ac:	6e731ca4 	bsl	v4.16b, v5.16b, v19.16b
   5a4b0:	ad001f66 	stp	q6, q7, [x27]
   5a4b4:	3d800304 	str	q4, [x24]
   5a4b8:	d1004318 	sub	x24, x24, #0x10
   5a4bc:	f1001c7f 	cmp	x3, #0x7
   5a4c0:	54fffb08 	b.hi	5a420 <pivco::simd::neon::dp_sweep_row_neon_general+0x100>  // b.pmore
   5a4c4:	9b087c00 	mul	x0, x0, x8
   5a4c8:	8b000920 	add	x0, x9, x0, lsl #2
   5a4cc:	f1000c7f 	cmp	x3, #0x3
   5a4d0:	54000369 	b.ls	5a53c <pivco::simd::neon::dp_sweep_row_neon_general+0x21c>  // b.plast
   5a4d4:	d1001063 	sub	x3, x3, #0x4
   5a4d8:	d37ef464 	lsl	x4, x3, #2
   5a4dc:	d37ff866 	lsl	x6, x3, #1
   5a4e0:	3ce46805 	ldr	q5, [x0, x4]
   5a4e4:	3ce46ae4 	ldr	q4, [x23, x4]
   5a4e8:	8b120064 	add	x4, x3, x18
   5a4ec:	fc666ac7 	ldr	d7, [x22, x6]
   5a4f0:	8b040ae5 	add	x5, x23, x4, lsl #2
   5a4f4:	8b0406c4 	add	x4, x22, x4, lsl #1
   5a4f8:	3dc000a6 	ldr	q6, [x5]
   5a4fc:	fd400090 	ldr	d16, [x4]
   5a500:	4f8290a5 	fmul	v5.4s, v5.4s, v2.s[0]
   5a504:	6ea1e492 	fcmgt	v18.4s, v4.4s, v1.4s
   5a508:	0ea31ce3 	orr	v3.8b, v7.8b, v3.8b
   5a50c:	4e25d485 	fadd	v5.4s, v4.4s, v5.4s
   5a510:	6ea4e424 	fcmgt	v4.4s, v1.4s, v4.4s
   5a514:	4e25d405 	fadd	v5.4s, v0.4s, v5.4s
   5a518:	4eb21c84 	orr	v4.16b, v4.16b, v18.16b
   5a51c:	6ea5e4d1 	fcmgt	v17.4s, v6.4s, v5.4s
   5a520:	6e205884 	mvn	v4.16b, v4.16b
   5a524:	4ef11c84 	orn	v4.16b, v4.16b, v17.16b
   5a528:	0e612891 	xtn	v17.4h, v4.4s
   5a52c:	6e651cc4 	bsl	v4.16b, v6.16b, v5.16b
   5a530:	2eb11e03 	bit	v3.8b, v16.8b, v17.8b
   5a534:	3d8000a4 	str	q4, [x5]
   5a538:	fd000083 	str	d3, [x4]
   5a53c:	f1000c7f 	cmp	x3, #0x3
   5a540:	54000263 	b.cc	5a58c <pivco::simd::neon::dp_sweep_row_neon_general+0x26c>  // b.lo, b.ul, b.last
   5a544:	bd400ae3 	ldr	s3, [x23, #8]
   5a548:	1e260063 	fmov	w3, s3
   5a54c:	53177863 	ubfx	w3, w3, #23, #8
   5a550:	7103f87f 	cmp	w3, #0xfe
   5a554:	54000228 	b.hi	5a598 <pivco::simd::neon::dp_sweep_row_neon_general+0x278>  // b.pmore
   5a558:	bd400804 	ldr	s4, [x0, #8]
   5a55c:	91000a43 	add	x3, x18, #0x2
   5a560:	1e240844 	fmul	s4, s2, s4
   5a564:	1e242863 	fadd	s3, s3, s4
   5a568:	bc637ae4 	ldr	s4, [x23, x3, lsl #2]
   5a56c:	1e232ac3 	fadd	s3, s22, s3
   5a570:	1e242060 	fcmp	s3, s4
   5a574:	54000125 	b.pl	5a598 <pivco::simd::neon::dp_sweep_row_neon_general+0x278>  // b.nfrst
   5a578:	79400ac4 	ldrh	w4, [x22, #4]
   5a57c:	bc237ae3 	str	s3, [x23, x3, lsl #2]
   5a580:	2a020084 	orr	w4, w4, w2
   5a584:	78237ac4 	strh	w4, [x22, x3, lsl #1]
   5a588:	14000004 	b	5a598 <pivco::simd::neon::dp_sweep_row_neon_general+0x278>
   5a58c:	b4fff1a3 	cbz	x3, 5a3c0 <pivco::simd::neon::dp_sweep_row_neon_general+0xa0>
   5a590:	f100087f 	cmp	x3, #0x2
   5a594:	54000261 	b.ne	5a5e0 <pivco::simd::neon::dp_sweep_row_neon_general+0x2c0>  // b.any
   5a598:	bd4006e3 	ldr	s3, [x23, #4]
   5a59c:	1e260063 	fmov	w3, s3
   5a5a0:	53177863 	ubfx	w3, w3, #23, #8
   5a5a4:	7103f87f 	cmp	w3, #0xfe
   5a5a8:	540001c8 	b.hi	5a5e0 <pivco::simd::neon::dp_sweep_row_neon_general+0x2c0>  // b.pmore
   5a5ac:	bd400404 	ldr	s4, [x0, #4]
   5a5b0:	91000643 	add	x3, x18, #0x1
   5a5b4:	1e240844 	fmul	s4, s2, s4
   5a5b8:	1e242863 	fadd	s3, s3, s4
   5a5bc:	bc637ae4 	ldr	s4, [x23, x3, lsl #2]
   5a5c0:	1e232ac3 	fadd	s3, s22, s3
   5a5c4:	1e242060 	fcmp	s3, s4
   5a5c8:	540000c5 	b.pl	5a5e0 <pivco::simd::neon::dp_sweep_row_neon_general+0x2c0>  // b.nfrst
   5a5cc:	794006c4 	ldrh	w4, [x22, #2]
   5a5d0:	bc237ae3 	str	s3, [x23, x3, lsl #2]
   5a5d4:	2a020084 	orr	w4, w4, w2
   5a5d8:	78237ac4 	strh	w4, [x22, x3, lsl #1]
   5a5dc:	d503201f 	nop
   5a5e0:	bd4002e3 	ldr	s3, [x23]
   5a5e4:	1e260063 	fmov	w3, s3
   5a5e8:	53177863 	ubfx	w3, w3, #23, #8
   5a5ec:	7103f87f 	cmp	w3, #0xfe
   5a5f0:	54ffee88 	b.hi	5a3c0 <pivco::simd::neon::dp_sweep_row_neon_general+0xa0>  // b.pmore
   5a5f4:	bd400004 	ldr	s4, [x0]
   5a5f8:	1e240842 	fmul	s2, s2, s4
   5a5fc:	1e222862 	fadd	s2, s3, s2
   5a600:	bc727ae3 	ldr	s3, [x23, x18, lsl #2]
   5a604:	1e222ac2 	fadd	s2, s22, s2
   5a608:	1e232040 	fcmp	s2, s3
   5a60c:	54ffeda5 	b.pl	5a3c0 <pivco::simd::neon::dp_sweep_row_neon_general+0xa0>  // b.nfrst
   5a610:	794002c0 	ldrh	w0, [x22]
   5a614:	bc327ae2 	str	s2, [x23, x18, lsl #2]
   5a618:	2a020000 	orr	w0, w0, w2
   5a61c:	78327ac0 	strh	w0, [x22, x18, lsl #1]
   5a620:	17ffff68 	b	5a3c0 <pivco::simd::neon::dp_sweep_row_neon_general+0xa0>
   5a624:	a9464ff4 	ldp	x20, x19, [sp, #96]
   5a628:	a94557f6 	ldp	x22, x21, [sp, #80]
   5a62c:	a9445ff8 	ldp	x24, x23, [sp, #64]
   5a630:	a94367fa 	ldp	x26, x25, [sp, #48]
   5a634:	f94013fb 	ldr	x27, [sp, #32]
   5a638:	a9417bfd 	ldp	x29, x30, [sp, #16]
   5a63c:	9101c3ff 	add	sp, sp, #0x70
   5a640:	d65f03c0 	ret
   5a644:	b0000588 	adrp	x8, 10b000 <anon.6e549f948b15864436b17a0940cbd00b.1.llvm.13603334316567038513+0x440>
   5a648:	9126e108 	add	x8, x8, #0x9b8
   5a64c:	aa1f03e0 	mov	x0, xzr
   5a650:	aa1303e1 	mov	x1, x19
   5a654:	aa0303e2 	mov	x2, x3
   5a658:	aa0803e3 	mov	x3, x8
   5a65c:	97fef207 	bl	16e78 <core::slice::index::slice_index_fail>
   5a660:	b0000582 	adrp	x2, 10b000 <anon.6e549f948b15864436b17a0940cbd00b.1.llvm.13603334316567038513+0x440>
   5a664:	91274042 	add	x2, x2, #0x9d0
   5a668:	97fef19d 	bl	16cdc <core::panicking::panic_bounds_check>
   5a66c:	d503201f 	nop
   5a670:	d503201f 	nop
   5a674:	d503201f 	nop
   5a678:	d503201f 	nop
   5a67c:	d503201f 	nop