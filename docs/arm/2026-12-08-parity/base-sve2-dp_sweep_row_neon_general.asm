00000000000591a0 <pivco::simd::neon::dp_sweep_row_neon_general>:
   591a0:	fc190fe8 	str	d8, [sp, #-112]!
   591a4:	a9017bfd 	stp	x29, x30, [sp, #16]
   591a8:	a9026ffc 	stp	x28, x27, [sp, #32]
   591ac:	a90367fa 	stp	x26, x25, [sp, #48]
   591b0:	a9045ff8 	stp	x24, x23, [sp, #64]
   591b4:	a90557f6 	stp	x22, x21, [sp, #80]
   591b8:	a9064ff4 	stp	x20, x19, [sp, #96]
   591bc:	910043fd 	add	x29, sp, #0x10
   591c0:	d10103ff 	sub	sp, sp, #0x40
   591c4:	043f57ff 	addvl	sp, sp, #-1
   591c8:	aa0403f3 	mov	x19, x4
   591cc:	eb03009f 	cmp	x4, x3
   591d0:	540029c2 	b.cs	59708 <pivco::simd::neon::dp_sweep_row_neon_general+0x568>  // b.hs, b.nlast
   591d4:	91000679 	add	x25, x19, #0x1
   591d8:	aa0203f6 	mov	x22, x2
   591dc:	d10043a8 	sub	x8, x29, #0x10
   591e0:	1e604008 	fmov	d8, d0
   591e4:	aa0703f4 	mov	x20, x7
   591e8:	aa0603f8 	mov	x24, x6
   591ec:	d37ffb22 	lsl	x2, x25, #1
   591f0:	aa0503f5 	mov	x21, x5
   591f4:	aa0003f7 	mov	x23, x0
   591f8:	aa1603e0 	mov	x0, x22
   591fc:	2a1f03e1 	mov	w1, wzr
   59200:	e5bf5d01 	str	z1, [x8, #-1, mul vl]
   59204:	97fedcbb 	bl	104f0 <memset@plt>
   59208:	d10043a8 	sub	x8, x29, #0x10
   5920c:	85bf5d18 	ldr	z24, [x8, #-1, mul vl]
   59210:	b4002698 	cbz	x24, 596e0 <pivco::simd::neon::dp_sweep_row_neon_general+0x540>
   59214:	a94727a1 	ldp	x1, x9, [x29, #112]
   59218:	8b1306cd 	add	x13, x22, x19, lsl #1
   5921c:	043f502e 	addvl	x14, sp, #1
   59220:	a9462bab 	ldp	x11, x10, [x29, #96]
   59224:	d10039ad 	sub	x13, x13, #0xe
   59228:	f94047a8 	ldr	x8, [x29, #136]
   5922c:	0460e3fb 	cnth	x27
   59230:	4e040700 	dup	v0.4s, v24.s[0]
   59234:	04a0e3fa 	cntw	x26
   59238:	05242302 	mov	z2.s, s24
   5923c:	f90025cd 	str	x13, [x14, #72]
   59240:	aa1603ed 	mov	x13, x22
   59244:	0430e7ed 	decb	x13
   59248:	6f03d7e3 	mvni	v3.4s, #0x7f, msl #16
   5924c:	2598e080 	ptrue	p0.s, vl4
   59250:	f90013ed 	str	x13, [sp, #32]
   59254:	2558e101 	ptrue	p1.h, vl8
   59258:	0f008424 	movi	v4.4h, #0x1
   5925c:	2558e082 	ptrue	p2.h, vl4
   59260:	2598e3e3 	ptrue	p3.s
   59264:	aa0903ed 	mov	x13, x9
   59268:	0431e7ed 	decb	x13, all, mul #2
   5926c:	9e630161 	ucvtf	d1, x11
   59270:	05c048e5 	mov	z5.s, #0x7f800000
   59274:	05c040e6 	mov	z6.s, #0xff000000
   59278:	8b180eac 	add	x12, x21, x24, lsl #3
   5927c:	f9000fed 	str	x13, [sp, #24]
   59280:	aa1703ed 	mov	x13, x23
   59284:	0431e7ed 	decb	x13, all, mul #2
   59288:	d37ef66f 	lsl	x15, x19, #2
   5928c:	d37ef510 	lsl	x16, x8, #2
   59290:	f9000bed 	str	x13, [sp, #16]
   59294:	cb1b02cd 	sub	x13, x22, x27
   59298:	5280003e 	mov	w30, #0x1                   	// #1
   5929c:	d2800086 	mov	x6, #0x4                   	// #4
   592a0:	f9001fed 	str	x13, [sp, #56]
   592a4:	aa0903ed 	mov	x13, x9
   592a8:	0430e7ed 	decb	x13
   592ac:	f9001bed 	str	x13, [sp, #48]
   592b0:	aa1703ed 	mov	x13, x23
   592b4:	0430e7ed 	decb	x13
   592b8:	f90017ed 	str	x13, [sp, #40]
   592bc:	14000003 	b	592c8 <pivco::simd::neon::dp_sweep_row_neon_general+0x128>
   592c0:	eb0c02bf 	cmp	x21, x12
   592c4:	540020e0 	b.eq	596e0 <pivco::simd::neon::dp_sweep_row_neon_general+0x540>  // b.none
   592c8:	f84086a0 	ldr	x0, [x21], #8
   592cc:	eb14001f 	cmp	x0, x20
   592d0:	54ffff88 	b.hi	592c0 <pivco::simd::neon::dp_sweep_row_neon_general+0x120>  // b.pmore
   592d4:	5100041c 	sub	w28, w0, #0x1
   592d8:	9adc23d1 	lsl	x17, x30, x28
   592dc:	eb11027f 	cmp	x19, x17
   592e0:	54ffff03 	b.cc	592c0 <pivco::simd::neon::dp_sweep_row_neon_general+0x120>  // b.lo, b.ul, b.last
   592e4:	eb01001f 	cmp	x0, x1
   592e8:	540021e2 	b.cs	59724 <pivco::simd::neon::dp_sweep_row_neon_general+0x584>  // b.hs, b.nlast
   592ec:	fc607950 	ldr	d16, [x10, x0, lsl #3]
   592f0:	cb00016d 	sub	x13, x11, x0
   592f4:	cb110332 	sub	x18, x25, x17
   592f8:	9e6301a7 	ucvtf	d7, x13
   592fc:	92400c0d 	and	x13, x0, #0xf
   59300:	1acd23ce 	lsl	w14, w30, w13
   59304:	1e672a07 	fadd	d7, d16, d7
   59308:	4e020dd0 	dup	v16.8h, w14
   5930c:	1e670907 	fmul	d7, d8, d7
   59310:	1e6128e7 	fadd	d7, d7, d1
   59314:	1e6240e7 	fcvt	s7, d7
   59318:	f100225f 	cmp	x18, #0x8
   5931c:	54000643 	b.cc	593e4 <pivco::simd::neon::dp_sweep_row_neon_general+0x244>  // b.lo, b.ul, b.last
   59320:	d1003122 	sub	x2, x9, #0xc
   59324:	9b007e0d 	mul	x13, x16, x0
   59328:	cb1107f8 	neg	x24, x17, lsl #1
   5932c:	d10072e5 	sub	x5, x23, #0x1c
   59330:	cb110844 	sub	x4, x2, x17, lsl #2
   59334:	d10032e2 	sub	x2, x23, #0xc
   59338:	cb110847 	sub	x7, x2, x17, lsl #2
   5933c:	043f5022 	addvl	x2, sp, #1
   59340:	f9402442 	ldr	x2, [x2, #72]
   59344:	8b0f00e3 	add	x3, x7, x15
   59348:	d1002252 	sub	x18, x18, #0x8
   5934c:	d10080e7 	sub	x7, x7, #0x20
   59350:	ad7fc871 	ldp	q17, q18, [x3, #-16]
   59354:	8b0f0083 	add	x3, x4, x15
   59358:	d1008084 	sub	x4, x4, #0x20
   5935c:	8b0d0063 	add	x3, x3, x13
   59360:	ad7fd073 	ldp	q19, q20, [x3, #-16]
   59364:	8b0f00a3 	add	x3, x5, x15
   59368:	d10080a5 	sub	x5, x5, #0x20
   5936c:	ad405875 	ldp	q21, q22, [x3]
   59370:	4f879294 	fmul	v20.4s, v20.4s, v7.s[0]
   59374:	6ea3e637 	fcmgt	v23.4s, v17.4s, v3.4s
   59378:	4f879273 	fmul	v19.4s, v19.4s, v7.s[0]
   5937c:	4e34d654 	fadd	v20.4s, v18.4s, v20.4s
   59380:	4e33d633 	fadd	v19.4s, v17.4s, v19.4s
   59384:	6eb1e471 	fcmgt	v17.4s, v3.4s, v17.4s
   59388:	4e34d414 	fadd	v20.4s, v0.4s, v20.4s
   5938c:	4e33d413 	fadd	v19.4s, v0.4s, v19.4s
   59390:	4eb71e31 	orr	v17.16b, v17.16b, v23.16b
   59394:	6eb3e6b5 	fcmgt	v21.4s, v21.4s, v19.4s
   59398:	4e351e31 	and	v17.16b, v17.16b, v21.16b
   5939c:	6eb4e6d5 	fcmgt	v21.4s, v22.4s, v20.4s
   593a0:	6ea3e656 	fcmgt	v22.4s, v18.4s, v3.4s
   593a4:	6eb2e472 	fcmgt	v18.4s, v3.4s, v18.4s
   593a8:	4eb61e52 	orr	v18.16b, v18.16b, v22.16b
   593ac:	25808234 	cmpne	p4.s, p0/z, z17.s, #0
   593b0:	4e351e52 	and	v18.16b, v18.16b, v21.16b
   593b4:	3cf86855 	ldr	q21, [x2, x24]
   593b8:	4e521a31 	uzp1	v17.8h, v17.8h, v18.8h
   593bc:	e540f073 	st1w	{z19.s}, p4, [x3]
   593c0:	25808255 	cmpne	p5.s, p0/z, z18.s, #0
   593c4:	4f1f5631 	shl	v17.8h, v17.8h, #15
   593c8:	25408634 	cmpne	p4.h, p1/z, z17.h, #0
   593cc:	4eb01eb1 	orr	v17.16b, v21.16b, v16.16b
   593d0:	e5465474 	st1w	{z20.s}, p5, [x3, x6, lsl #2]
   593d4:	e4a0f051 	st1h	{z17.h}, p4, [x2]
   593d8:	d1004042 	sub	x2, x2, #0x10
   593dc:	f1001e5f 	cmp	x18, #0x7
   593e0:	54fffb28 	b.hi	59344 <pivco::simd::neon::dp_sweep_row_neon_general+0x1a4>  // b.pmore
   593e4:	9b087c04 	mul	x4, x0, x8
   593e8:	f1000e5f 	cmp	x18, #0x3
   593ec:	540003a9 	b.ls	59460 <pivco::simd::neon::dp_sweep_row_neon_general+0x2c0>  // b.plast
   593f0:	d1001252 	sub	x18, x18, #0x4
   593f4:	8b04092d 	add	x13, x9, x4, lsl #2
   593f8:	d37ef642 	lsl	x2, x18, #2
   593fc:	3ce269b2 	ldr	q18, [x13, x2]
   59400:	3ce26af1 	ldr	q17, [x23, x2]
   59404:	8b11024d 	add	x13, x18, x17
   59408:	d37ef5a2 	lsl	x2, x13, #2
   5940c:	3ce26af3 	ldr	q19, [x23, x2]
   59410:	d37ffa42 	lsl	x2, x18, #1
   59414:	fc626ad4 	ldr	d20, [x22, x2]
   59418:	4f879252 	fmul	v18.4s, v18.4s, v7.s[0]
   5941c:	6ea3e635 	fcmgt	v21.4s, v17.4s, v3.4s
   59420:	4e32d632 	fadd	v18.4s, v17.4s, v18.4s
   59424:	6eb1e471 	fcmgt	v17.4s, v3.4s, v17.4s
   59428:	0eb01e90 	orr	v16.8b, v20.8b, v16.8b
   5942c:	4e32d412 	fadd	v18.4s, v0.4s, v18.4s
   59430:	04f53e31 	nbsl	z17.d, z17.d, z21.d, z17.d
   59434:	6eb2e673 	fcmgt	v19.4s, v19.4s, v18.4s
   59438:	4ef31e31 	orn	v17.16b, v17.16b, v19.16b
   5943c:	0e612a31 	xtn	v17.4h, v17.4s
   59440:	2e241e31 	eor	v17.8b, v17.8b, v4.8b
   59444:	2f10a633 	uxtl	v19.4s, v17.4h
   59448:	0f1f5631 	shl	v17.4h, v17.4h, #15
   5944c:	4f3f5673 	shl	v19.4s, v19.4s, #31
   59450:	25808274 	cmpne	p4.s, p0/z, z19.s, #0
   59454:	e54d52f2 	st1w	{z18.s}, p4, [x23, x13, lsl #2]
   59458:	25408a34 	cmpne	p4.h, p2/z, z17.h, #0
   5945c:	e4ad52d0 	st1h	{z16.h}, p4, [x22, x13, lsl #1]
   59460:	b4fff312 	cbz	x18, 592c0 <pivco::simd::neon::dp_sweep_row_neon_general+0x120>
   59464:	eb1a025f 	cmp	x18, x26
   59468:	54000482 	b.cs	594f8 <pivco::simd::neon::dp_sweep_row_neon_general+0x358>  // b.hs, b.nlast
   5946c:	aa1203fc 	mov	x28, x18
   59470:	9b007e00 	mul	x0, x16, x0
   59474:	d1000ac3 	sub	x3, x22, #0x2
   59478:	8b110382 	add	x2, x28, x17
   5947c:	d10012e4 	sub	x4, x23, #0x4
   59480:	aa1f03ed 	mov	x13, xzr
   59484:	8b1c0472 	add	x18, x3, x28, lsl #1
   59488:	8b020471 	add	x17, x3, x2, lsl #1
   5948c:	d1001123 	sub	x3, x9, #0x4
   59490:	8b020882 	add	x2, x4, x2, lsl #2
   59494:	8b1c0884 	add	x4, x4, x28, lsl #2
   59498:	8b1c0800 	add	x0, x0, x28, lsl #2
   5949c:	8b000060 	add	x0, x3, x0
   594a0:	cb1c03e3 	neg	x3, x28
   594a4:	14000004 	b	594b4 <pivco::simd::neon::dp_sweep_row_neon_general+0x314>
   594a8:	d10005ad 	sub	x13, x13, #0x1
   594ac:	eb0d007f 	cmp	x3, x13
   594b0:	54fff080 	b.eq	592c0 <pivco::simd::neon::dp_sweep_row_neon_general+0x120>  // b.none
   594b4:	bc6d7890 	ldr	s16, [x4, x13, lsl #2]
   594b8:	1e260205 	fmov	w5, s16
   594bc:	531778a5 	ubfx	w5, w5, #23, #8
   594c0:	7103fcbf 	cmp	w5, #0xff
   594c4:	54ffff22 	b.cs	594a8 <pivco::simd::neon::dp_sweep_row_neon_general+0x308>  // b.hs, b.nlast
   594c8:	bc6d7811 	ldr	s17, [x0, x13, lsl #2]
   594cc:	1e270a31 	fmul	s17, s17, s7
   594d0:	1e312a10 	fadd	s16, s16, s17
   594d4:	bc6d7851 	ldr	s17, [x2, x13, lsl #2]
   594d8:	1e302b10 	fadd	s16, s24, s16
   594dc:	1e312200 	fcmp	s16, s17
   594e0:	54fffe45 	b.pl	594a8 <pivco::simd::neon::dp_sweep_row_neon_general+0x308>  // b.nfrst
   594e4:	786d7a45 	ldrh	w5, [x18, x13, lsl #1]
   594e8:	bc2d7850 	str	s16, [x2, x13, lsl #2]
   594ec:	2a0e00a5 	orr	w5, w5, w14
   594f0:	782d7a25 	strh	w5, [x17, x13, lsl #1]
   594f4:	17ffffed 	b	594a8 <pivco::simd::neon::dp_sweep_row_neon_general+0x308>
   594f8:	9240178d 	and	x13, x28, #0x3f
   594fc:	52800082 	mov	w2, #0x4                   	// #4
   59500:	52800058 	mov	w24, #0x2                   	// #2
   59504:	8b110243 	add	x3, x18, x17
   59508:	8b120ae7 	add	x7, x23, x18, lsl #2
   5950c:	9acd2042 	lsl	x2, x2, x13
   59510:	9acd230d 	lsl	x13, x24, x13
   59514:	8b1206d8 	add	x24, x22, x18, lsl #1
   59518:	8b030ae5 	add	x5, x23, x3, lsl #2
   5951c:	8b0306c3 	add	x3, x22, x3, lsl #1
   59520:	8b0d02cd 	add	x13, x22, x13
   59524:	8b0202e2 	add	x2, x23, x2
   59528:	eb1801bf 	cmp	x13, x24
   5952c:	fa4332c2 	ccmp	x22, x3, #0x2, cc	// cc = lo, ul, last
   59530:	1a9f27ed 	cset	w13, cc	// cc = lo, ul, last
   59534:	eb0502ff 	cmp	x23, x5
   59538:	fa473042 	ccmp	x2, x7, #0x2, cc	// cc = lo, ul, last
   5953c:	54fff983 	b.cc	5946c <pivco::simd::neon::dp_sweep_row_neon_general+0x2cc>  // b.lo, b.ul, b.last
   59540:	3707f96d 	tbnz	w13, #0, 5946c <pivco::simd::neon::dp_sweep_row_neon_general+0x2cc>
   59544:	eb1b025f 	cmp	x18, x27
   59548:	54000062 	b.cs	59554 <pivco::simd::neon::dp_sweep_row_neon_general+0x3b4>  // b.hs, b.nlast
   5954c:	aa1f03ed 	mov	x13, xzr
   59550:	1400003c 	b	59640 <pivco::simd::neon::dp_sweep_row_neon_general+0x4a0>
   59554:	9adb0a4d 	udiv	x13, x18, x27
   59558:	f9400bf9 	ldr	x25, [sp, #16]
   5955c:	9b007e03 	mul	x3, x16, x0
   59560:	052420f0 	mov	z16.s, s7
   59564:	8b11025a 	add	x26, x18, x17
   59568:	aa1f03e2 	mov	x2, xzr
   5956c:	8b120863 	add	x3, x3, x18, lsl #2
   59570:	8b120b38 	add	x24, x25, x18, lsl #2
   59574:	9b1b7dad 	mul	x13, x13, x27
   59578:	a941efe7 	ldp	x7, x27, [sp, #24]
   5957c:	056039d1 	mov	z17.h, w14
   59580:	cb0d025c 	sub	x28, x18, x13
   59584:	8b120765 	add	x5, x27, x18, lsl #1
   59588:	8b0300e7 	add	x7, x7, x3
   5958c:	8b1a0763 	add	x3, x27, x26, lsl #1
   59590:	8b1a0b3a 	add	x26, x25, x26, lsl #2
   59594:	d503201f 	nop
   59598:	d503201f 	nop
   5959c:	d503201f 	nop
   595a0:	a5424f12 	ld1w	{z18.s}, p3/z, [x24, x2, lsl #2]
   595a4:	8b020b1b 	add	x27, x24, x2, lsl #2
   595a8:	85804773 	ldr	z19, [x27, #1, mul vl]
   595ac:	8b0208fb 	add	x27, x7, x2, lsl #2
   595b0:	04619e54 	lsl	z20.s, z18.s, #1
   595b4:	24940cd4 	cmphi	p4.s, p3/z, z6.s, z20.s
   595b8:	04619e74 	lsl	z20.s, z19.s, #1
   595bc:	24940cd5 	cmphi	p5.s, p3/z, z6.s, z20.s
   595c0:	a54250f4 	ld1w	{z20.s}, p4/z, [x7, x2, lsl #2]
   595c4:	a541b775 	ld1w	{z21.s}, p5/z, [x27, #1, mul vl]
   595c8:	8b020b5b 	add	x27, x26, x2, lsl #2
   595cc:	05654886 	uzp1	p6.h, p4.h, p5.h
   595d0:	65900a94 	fmul	z20.s, z20.s, z16.s
   595d4:	65900ab5 	fmul	z21.s, z21.s, z16.s
   595d8:	65940252 	fadd	z18.s, z18.s, z20.s
   595dc:	a541b774 	ld1w	{z20.s}, p5/z, [x27, #1, mul vl]
   595e0:	65950273 	fadd	z19.s, z19.s, z21.s
   595e4:	a5425355 	ld1w	{z21.s}, p4/z, [x26, x2, lsl #2]
   595e8:	65920052 	fadd	z18.s, z2.s, z18.s
   595ec:	65930053 	fadd	z19.s, z2.s, z19.s
   595f0:	65934e98 	fcmgt	p8.s, p3/z, z20.s, z19.s
   595f4:	65924eb7 	fcmgt	p7.s, p3/z, z21.s, z18.s
   595f8:	056848e9 	uzp1	p9.h, p7.h, p8.h
   595fc:	25075087 	and	p7.b, p4/z, p4.b, p7.b
   59600:	250854a4 	and	p4.b, p5/z, p5.b, p8.b
   59604:	e5425f52 	st1w	{z18.s}, p7, [x26, x2, lsl #2]
   59608:	e541f373 	st1w	{z19.s}, p4, [x27, #1, mul vl]
   5960c:	250958c6 	and	p6.b, p6/z, p6.b, p9.b
   59610:	a4a258b2 	ld1h	{z18.h}, p6/z, [x5, x2, lsl #1]
   59614:	04713252 	orr	z18.d, z18.d, z17.d
   59618:	e4a25872 	st1h	{z18.h}, p6, [x3, x2, lsl #1]
   5961c:	0470e7e2 	dech	x2
   59620:	ab0201bf 	cmn	x13, x2
   59624:	54fffbe1 	b.ne	595a0 <pivco::simd::neon::dp_sweep_row_neon_general+0x400>  // b.any
   59628:	04a0e3fa 	cntw	x26
   5962c:	0460e3fb 	cnth	x27
   59630:	91000679 	add	x25, x19, #0x1
   59634:	b4ffe47c 	cbz	x28, 592c0 <pivco::simd::neon::dp_sweep_row_neon_general+0x120>
   59638:	eb1a039f 	cmp	x28, x26
   5963c:	54fff1a3 	b.cc	59470 <pivco::simd::neon::dp_sweep_row_neon_general+0x2d0>  // b.lo, b.ul, b.last
   59640:	9ada0a43 	udiv	x3, x18, x26
   59644:	8b040244 	add	x4, x18, x4
   59648:	052420f0 	mov	z16.s, s7
   5964c:	aa1f03e2 	mov	x2, xzr
   59650:	05a039d1 	mov	z17.s, w14
   59654:	9b1ac87c 	msub	x28, x3, x26, x18
   59658:	a9430fe7 	ldp	x7, x3, [sp, #48]
   5965c:	cb0d08e7 	sub	x7, x7, x13, lsl #2
   59660:	cb0d0465 	sub	x5, x3, x13, lsl #1
   59664:	8b0408e4 	add	x4, x7, x4, lsl #2
   59668:	f94017e7 	ldr	x7, [sp, #40]
   5966c:	8b1204a3 	add	x3, x5, x18, lsl #1
   59670:	cb0d08f8 	sub	x24, x7, x13, lsl #2
   59674:	8b110247 	add	x7, x18, x17
   59678:	8b0704a5 	add	x5, x5, x7, lsl #1
   5967c:	8b070b07 	add	x7, x24, x7, lsl #2
   59680:	8b120b18 	add	x24, x24, x18, lsl #2
   59684:	cb120392 	sub	x18, x28, x18
   59688:	8b1201ad 	add	x13, x13, x18
   5968c:	a5424f12 	ld1w	{z18.s}, p3/z, [x24, x2, lsl #2]
   59690:	0420be53 	movprfx	z19, z18
   59694:	049cae53 	fabs	z19.s, p3/m, z18.s
   59698:	65934cb4 	fcmgt	p4.s, p3/z, z5.s, z19.s
   5969c:	65854e75 	fcmgt	p5.s, p3/z, z19.s, z5.s
   596a0:	250456b4 	mov	p4.b, p5/m, p5.b
   596a4:	a5425093 	ld1w	{z19.s}, p4/z, [x4, x2, lsl #2]
   596a8:	65900a73 	fmul	z19.s, z19.s, z16.s
   596ac:	65930252 	fadd	z18.s, z18.s, z19.s
   596b0:	a54250f3 	ld1w	{z19.s}, p4/z, [x7, x2, lsl #2]
   596b4:	65920052 	fadd	z18.s, z2.s, z18.s
   596b8:	65925274 	fcmgt	p4.s, p4/z, z19.s, z18.s
   596bc:	e54250f2 	st1w	{z18.s}, p4, [x7, x2, lsl #2]
   596c0:	a4c25072 	ld1h	{z18.s}, p4/z, [x3, x2, lsl #1]
   596c4:	04713252 	orr	z18.d, z18.d, z17.d
   596c8:	e4c250b2 	st1h	{z18.s}, p4, [x5, x2, lsl #1]
   596cc:	04b0e7e2 	decw	x2
   596d0:	eb0201bf 	cmp	x13, x2
   596d4:	54fffdc1 	b.ne	5968c <pivco::simd::neon::dp_sweep_row_neon_general+0x4ec>  // b.any
   596d8:	b5ffecdc 	cbnz	x28, 59470 <pivco::simd::neon::dp_sweep_row_neon_general+0x2d0>
   596dc:	17fffef9 	b	592c0 <pivco::simd::neon::dp_sweep_row_neon_general+0x120>
   596e0:	043f503f 	addvl	sp, sp, #1
   596e4:	910103ff 	add	sp, sp, #0x40
   596e8:	a9464ff4 	ldp	x20, x19, [sp, #96]
   596ec:	a94557f6 	ldp	x22, x21, [sp, #80]
   596f0:	a9445ff8 	ldp	x24, x23, [sp, #64]
   596f4:	a94367fa 	ldp	x26, x25, [sp, #48]
   596f8:	a9426ffc 	ldp	x28, x27, [sp, #32]
   596fc:	a9417bfd 	ldp	x29, x30, [sp, #16]
   59700:	fc4707e8 	ldr	d8, [sp], #112
   59704:	d65f03c0 	ret
   59708:	d0000508 	adrp	x8, fb000 <anon.4e1bb71c0ffada3e5c1b6a5e0c2885fe.1.llvm.7194053958062690274+0x3f0>
   5970c:	9127c108 	add	x8, x8, #0x9f0
   59710:	aa1f03e0 	mov	x0, xzr
   59714:	aa1303e1 	mov	x1, x19
   59718:	aa0303e2 	mov	x2, x3
   5971c:	aa0803e3 	mov	x3, x8
   59720:	97fef56e 	bl	16cd8 <core::slice::index::slice_index_fail>
   59724:	d0000502 	adrp	x2, fb000 <anon.4e1bb71c0ffada3e5c1b6a5e0c2885fe.1.llvm.7194053958062690274+0x3f0>
   59728:	91282042 	add	x2, x2, #0xa08
   5972c:	97fef504 	bl	16b3c <core::panicking::panic_bounds_check>
   59730:	d503201f 	nop
   59734:	d503201f 	nop
   59738:	d503201f 	nop
   5973c:	d503201f 	nop